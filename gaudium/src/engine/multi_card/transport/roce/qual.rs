//! Standalone single-process live Gaudi 2 scale-up RoCEv2 border qualification CLI
//! (`--roce-border-qual`).
//!
//! Exercises exact Flash-422B pipeline border payloads (`10 KiB`, `33,792 B`, `40 KiB`,
//! `135,168 B`, `8.25 MiB`, `10.0 MiB`, and `16.0 MiB`) across `2..=8` HLS2 Gaudi 2 cards
//! (default 4-card Flash chain `0,2,1,3`) through [`LiveScaleUpHub`] (`G2CFirm-SDK@07f01384`):
//!
//! - Both single-hop `ExchangeStepSpec::send_recv` and simultaneous `(N - 1)`-hop
//!   `ExchangeStepSpec::send_recv_matrix` (`0->1, 1->2, 2->3` in one launch).
//! - `ScaleUpRoceTransport<LiveScaleUpRdmaOps>` double-buffered `TxWqe`/`RxWqe`/`Cqe` smoke test.
//! - `ExchangeWaiter::ComputeEdma(0)` (SM2 monitor row 642).
//! - 24-slot resident `nic-up-prog` directory cache hits (`slot_evictions == 0`).
//! - 50 MHz PSOC `device_span_timestamps` (`20 ns/tick`) and `ExchangeRunReport` telemetry.
//! - Fail-closed pre-open checks (`--nemochonk-net-fw`, HLS2 wiring, `/dev/infiniband/uverbs*`,
//!   pinned joined SCAL override `compute-net.json`/`mme-sram-net.json`, `before_a_card()`, never
//!   silently downgrading to `HostMemory`) and clean drain/teardown on every exit (`AGENTS.md §6.6`).

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use super::live::{
    checked_exchange_span, BorderTransfer, LiveExchangeTelemetry, LiveRoceConfig, LiveScaleUpHub,
    LiveScaleUpRdmaOps, DEFAULT_LIVE_STRIPE_CUTOFF_BYTES, LIVE_SDK_REV, MAX_LIVE_EXCHANGE_BYTES,
    MAX_LIVE_RESIDENT_SLOTS,
};
use super::topology::RocePreOpenReport;
use super::ScaleUpRoceTransport;
use crate::engine::multi_card::pci::{parse_pci_list, resolve_pci_cards};
use crate::engine::multi_card::transport::{
    BorderBank, CardRank, CardSpan, CardTransport, TransferKind, TransferTag, TransportKind,
};
use crate::live_report::LiveReporter;
use g2cf_exec::packets::dag::ExchangeWaiter;
use g2cf_exec::runtime::collective::{ExchangeRunReport, ExchangeScale};
use std::path::Path;
use std::time::Duration;

/// Standalone CLI command flag for single-process live Gaudi 2 RoCEv2 border qualification.
pub const ROCE_BORDER_QUAL_FLAG: &str = "--roce-border-qual";

/// Exact Flash-422B decode & prefill pipeline border payload suite (bytes, all 16 B aligned and
/// `<= MAX_LIVE_EXCHANGE_BYTES = 16 MiB`):
/// - `10 KiB`: 1-stream `T=1` decode border (`> 8,192 B` 3-port striped)
/// - `33,792 B`: Flash-422B 3-stream wide-residual `T=1` decode border (`3 * 5,632 * 2 B`)
/// - `40 KiB`: 1-stream `T=4` MTP-3 decode border
/// - `135,168 B`: Flash-422B 3-stream wide-residual `T=4` MTP-3 decode border (`4 * 33,792 B`)
/// - `8.25 MiB`: Flash-422B 3-stream `T=256` prefill tile border (`256 * 33,792 B`)
/// - `10.0 MiB`: 1-stream `T=1,024` prefill tile border (`1,024 * 10,240 B`)
/// - `16.0 MiB`: `G2CFirm-SDK@07f01384` `MAX_EXCHANGE_BYTES` ceiling
pub const FLASH_BORDER_PAYLOADS: &[(&str, u64)] = &[
    ("10KiB_decode_1stream_T1", 10_240),
    ("33792B_flash_3stream_T1", 33_792),
    ("40KiB_decode_1stream_T4", 40_960),
    ("135168B_flash_3stream_T4", 135_168),
    ("8.25MiB_flash_3stream_T256", 8_650_752),
    ("10.0MiB_prefill_1stream_T1024", 10_485_760),
    ("16.0MiB_sdk_max_exchange", MAX_LIVE_EXCHANGE_BYTES),
];

/// Default 4-card Flash-422B HLS2 module chain (`[0, 2, 1, 3]`).
pub const DEFAULT_QUAL_MODULES: &[u8] = &[0, 2, 1, 3];
/// Default measured iterations per `(mode, payload)` after 1 warmup registration launch.
pub const DEFAULT_QUAL_ITERS: usize = 4;
/// Per-card 32-bit-leased `ExchangeMemory::hbm` size (64 MiB: disjoint 16 MiB TX + 16 MiB RX slots).
pub const QUAL_EXCHANGE_HBM_BYTES: u32 = 64 << 20;

const TX_SLOT_OFFSET: u64 = 1 << 20; // [1 MiB .. 17 MiB) — strictly past dummy_tx/dummy_rx
const RX_SLOT_OFFSET: u64 = 32 << 20; // [32 MiB .. 48 MiB) — strictly disjoint from TX_SLOT_OFFSET
const PSOC_US_PER_TICK: f64 = 0.02; // 50 MHz PSOC counter = 20 ns/tick

/// Parsed CLI options for `--roce-border-qual`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoceBorderQualArgs {
    /// Ordered HLS2 module IDs (`2..=8` distinct values in `0..8`), or PCI strings resolved at open.
    pub modules: Option<Vec<u8>>,
    /// Optional raw PCI list passed via `--cards <pci0,pci1,...>` (contains `:`).
    pub pci_cards: Option<String>,
    /// Measured iterations per `(mode, payload)` after 1 warmup launch (`>= 1`).
    pub iters: usize,
    /// Explicit opt-in `--nemochonk-net-fw` (must be `true` or pre-open refuses fail-closed).
    pub allow_network_firmware: bool,
    /// Enable per-hop FNV integrity checksums inside the `ScaleUpRoceTransport` smoke pass.
    pub verify_transport: bool,
}

impl Default for RoceBorderQualArgs {
    fn default() -> Self {
        Self {
            modules: Some(DEFAULT_QUAL_MODULES.to_vec()),
            pci_cards: None,
            iters: DEFAULT_QUAL_ITERS,
            allow_network_firmware: false,
            verify_transport: false,
        }
    }
}

/// Parses `--roce-border-qual` arguments without opening any device.
pub fn parse_qual_args(args: &[String]) -> Result<RoceBorderQualArgs, String> {
    let mut out = RoceBorderQualArgs::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--nemochonk-net-fw" => {
                out.allow_network_firmware = true;
                i += 1;
            }
            "--verify-transport" => {
                out.verify_transport = true;
                i += 1;
            }
            "--cards" => {
                let raw = args
                    .get(i + 1)
                    .ok_or("--cards requires a comma-separated list of HLS2 module IDs (e.g. 0,2,1,3) or PCI addresses")?;
                if raw.contains(':') {
                    // Validate PCI list syntax immediately (fail closed before any card probe).
                    let pcis = parse_pci_list(raw)?;
                    if !(2..=8).contains(&pcis.len()) {
                        return Err(format!(
                            "--roce-border-qual requires 2..=8 cards, got {}",
                            pcis.len()
                        ));
                    }
                    out.modules = None;
                    out.pci_cards = Some(raw.clone());
                } else {
                    let mods = parse_module_list(raw)?;
                    out.modules = Some(mods);
                    out.pci_cards = None;
                }
                i += 2;
            }
            "--iters" => {
                let raw = args.get(i + 1).ok_or("--iters requires a positive integer")?;
                let n: usize = raw
                    .parse()
                    .map_err(|_| format!("invalid --iters value {raw:?}: expected positive integer"))?;
                if n == 0 {
                    return Err("--iters must be >= 1 to exercise resident directory slot hits".into());
                }
                out.iters = n;
                i += 2;
            }
            other => {
                return Err(format!(
                    "unknown --roce-border-qual option {other:?} (supported: --nemochonk-net-fw, --cards <ids|pcis>, --iters <n>, --verify-transport)"
                ));
            }
        }
    }
    Ok(out)
}

fn parse_module_list(raw: &str) -> Result<Vec<u8>, String> {
    let mut mods = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        let trimmed = trimmed.strip_prefix('m').unwrap_or(trimmed);
        let id: u8 = trimmed
            .parse()
            .map_err(|_| format!("invalid HLS2 module id {part:?} in --cards {raw:?}"))?;
        if id >= 8 {
            return Err(format!("HLS2 module id {id} out of range 0..8"));
        }
        if mods.contains(&id) {
            return Err(format!("duplicate HLS2 module id {id} in --cards {raw:?}"));
        }
        mods.push(id);
    }
    if !(2..=8).contains(&mods.len()) {
        return Err(format!(
            "--roce-border-qual requires 2..=8 distinct HLS2 module IDs, got {}",
            mods.len()
        ));
    }
    Ok(mods)
}

/// Measured result for one `(mode, payload)` qualification case.
#[derive(Clone, Debug, PartialEq)]
pub struct RoceQualCaseReport {
    pub label: String,
    pub mode: &'static str,
    pub hops: usize,
    pub bytes_per_hop: u64,
    pub iters: usize,
    pub slot_hits_delta: u64,
    pub host_p50_us: f64,
    pub host_min_us: f64,
    pub host_max_us: f64,
    pub psoc_p50_us: Option<f64>,
    pub agg_gbps_p50: f64,
    pub bit_diffs: u64,
}

/// Complete qualification scorecard returned by [`run_qual_on_hub`].
#[derive(Clone, Debug, PartialEq)]
pub struct RoceQualSummary {
    pub sdk_rev: &'static str,
    pub modules: Vec<u8>,
    pub waiter: ExchangeWaiter,
    pub cases: Vec<RoceQualCaseReport>,
    pub transport_smoke_ok: bool,
    pub total_bit_diffs: u64,
    pub telemetry: LiveExchangeTelemetry,
    pub clean_teardown: bool,
}

impl RoceQualSummary {
    pub fn format_scorecard(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!(
            "ROCE_BORDER_QUAL_OK sdk={} modules={:?} waiter={:?} cases={} slots={}/{} hits={} evictions={} psoc_ts={} bit_diffs={} transport_smoke={} clean_teardown={}\n",
            self.sdk_rev,
            self.modules,
            self.waiter,
            self.cases.len(),
            self.telemetry.slot_registrations,
            MAX_LIVE_RESIDENT_SLOTS,
            self.telemetry.cached_slot_hits,
            self.telemetry.slot_evictions,
            self.telemetry.last_device_span_us.is_some(),
            self.total_bit_diffs,
            self.transport_smoke_ok,
            self.clean_teardown,
        ));
        s.push_str("  case                                 mode              hops     bytes   iters  hits   host_p50_us  psoc_p50_us   agg_GB/s  diffs\n");
        for c in &self.cases {
            let psoc = c
                .psoc_p50_us
                .map(|v| format!("{v:>11.2}"))
                .unwrap_or_else(|| "       none".to_string());
            s.push_str(&format!(
                "  {:<36} {:<16} {:>4} {:>10} {:>6} {:>5} {:>12.2} {} {:>10.2} {:>6}\n",
                c.label,
                c.mode,
                c.hops,
                c.bytes_per_hop,
                c.iters,
                c.slot_hits_delta,
                c.host_p50_us,
                psoc,
                c.agg_gbps_p50,
                c.bit_diffs,
            ));
        }
        s
    }
}

/// Deterministic non-repeating pattern generator for exact end-to-end byte verification.
fn fill_pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut out = vec![0u8; len];
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    for chunk in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let b = x.to_le_bytes();
        chunk.copy_from_slice(&b[..chunk.len()]);
    }
    out
}

fn slot_span(hub: &LiveScaleUpHub, rank: usize, offset: u64, bytes: u64) -> Result<CardSpan, String> {
    let mem = hub
        .memory()
        .get(rank)
        .ok_or_else(|| format!("rank {rank} out of range {}", hub.world_size()))?;
    let addr = mem
        .hbm
        .address()
        .checked_add(offset)
        .ok_or("qual slot device address overflow")?;
    let span = CardSpan::checked_hbm(addr, 0, offset, bytes)?;
    let _ = checked_exchange_span(span, mem)?;
    Ok(span)
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn report_psoc_max_us(report: &ExchangeRunReport) -> Option<f64> {
    report.device_span_ticks.as_ref().and_then(|ticks| {
        ticks
            .iter()
            .map(|&t| t as f64 * PSOC_US_PER_TICK)
            .reduce(f64::max)
    })
}

fn verify_exact_bytes(label: &str, hop_desc: &str, want: &[u8], got: &[u8]) -> Result<(), String> {
    if want.len() != got.len() {
        return Err(format!(
            "{label} ({hop_desc}): RX length {} != TX length {}",
            got.len(),
            want.len()
        ));
    }
    if want != got {
        let first = want
            .iter()
            .zip(got.iter())
            .position(|(a, b)| a != b)
            .unwrap_or(0);
        return Err(format!(
            "{label} ({hop_desc}): bit mismatch at byte {first} (want {:#04x}, got {:#04x})",
            want[first], got[first]
        ));
    }
    Ok(())
}

/// Runs one `(mode, hops, bytes)` case: warmup (registers slot + verifies 0 bit diffs), followed
/// by `iters` measured launches (asserting `slot_cache_hits` increments on every launch and
/// re-verifying fresh deterministic bytes on the final launch).
fn run_border_case(
    hub: &LiveScaleUpHub,
    label: String,
    use_matrix: bool,
    hop_pairs: &[(usize, usize)],
    bytes: u64,
    iters: usize,
    seed_base: u64,
) -> Result<RoceQualCaseReport, String> {
    let mut transfers = Vec::with_capacity(hop_pairs.len());
    for &(src, dst) in hop_pairs {
        let src_span = slot_span(hub, src, TX_SLOT_OFFSET, bytes)?;
        let dst_span = slot_span(hub, dst, RX_SLOT_OFFSET, bytes)?;
        transfers.push(BorderTransfer {
            src_rank: CardRank(src),
            dst_rank: CardRank(dst),
            src_span,
            dst_span,
        });
    }

    let zero_poison = vec![0u8; bytes as usize];
    let mut warmup_payloads = Vec::with_capacity(transfers.len());
    for (idx, t) in transfers.iter().enumerate() {
        let pat = fill_pattern(bytes as usize, seed_base.wrapping_add(idx as u64 + 1));
        hub.upload_span(t.src_rank.0, t.src_span, &pat)?;
        hub.upload_span(t.dst_rank.0, t.dst_span, &zero_poison)?;
        warmup_payloads.push(pat);
    }

    // 1. Warmup launch registers the resident directory slot (or hits if already registered).
    let warmup_rep = if use_matrix {
        hub.execute_border_matrix(&transfers)?
    } else {
        hub.execute_border_send_recv(&transfers)?
    };
    if report_psoc_max_us(&warmup_rep).is_none() {
        return Err(format!(
            "{label}: expected 50 MHz PSOC device_span_ticks on warmup report"
        ));
    }
    for (t, want) in transfers.iter().zip(&warmup_payloads) {
        let got = hub.download_span(t.dst_rank.0, t.dst_span)?;
        verify_exact_bytes(
            &label,
            &format!("warmup {}->{}", t.src_rank.0, t.dst_rank.0),
            want,
            &got,
        )?;
    }

    // 2. Measured launches: fresh pattern on the final iteration verifies zero stale-buffer reuse,
    //    while all `iters` runs hit the pre-registered resident `nic-up-prog` directory slot.
    let hits_before = hub.telemetry()?.cached_slot_hits;
    let mut host_samples = Vec::with_capacity(iters);
    let mut psoc_samples = Vec::with_capacity(iters);
    let mut final_payloads = Vec::new();
    for iter in 0..iters {
        if iter + 1 == iters {
            for (idx, t) in transfers.iter().enumerate() {
                let pat = fill_pattern(
                    bytes as usize,
                    seed_base
                        .wrapping_add(0x55aa_0000)
                        .wrapping_add((idx as u64 + 1) * 17),
                );
                hub.upload_span(t.src_rank.0, t.src_span, &pat)?;
                hub.upload_span(t.dst_rank.0, t.dst_span, &zero_poison)?;
                final_payloads.push(pat);
            }
        }
        let rep = if use_matrix {
            hub.execute_border_matrix(&transfers)?
        } else {
            hub.execute_border_send_recv(&transfers)?
        };
        host_samples.push(rep.submit_to_drain.as_secs_f64() * 1e6);
        if let Some(p) = report_psoc_max_us(&rep) {
            psoc_samples.push(p);
        }
    }
    let hits_after = hub.telemetry()?.cached_slot_hits;
    let slot_hits_delta = hits_after.saturating_sub(hits_before);
    if slot_hits_delta < iters as u64 {
        return Err(format!(
            "{label}: expected >= {iters} resident slot cache hits during measured loop, got {slot_hits_delta}"
        ));
    }
    for (t, want) in transfers.iter().zip(&final_payloads) {
        let got = hub.download_span(t.dst_rank.0, t.dst_span)?;
        verify_exact_bytes(
            &label,
            &format!("final {}->{}", t.src_rank.0, t.dst_rank.0),
            want,
            &got,
        )?;
    }

    let host_min_us = host_samples
        .iter()
        .copied()
        .reduce(f64::min)
        .unwrap_or(0.0);
    let host_max_us = host_samples
        .iter()
        .copied()
        .reduce(f64::max)
        .unwrap_or(0.0);
    let host_p50_us = median(&mut host_samples);
    let psoc_p50_us = if psoc_samples.is_empty() {
        None
    } else {
        Some(median(&mut psoc_samples))
    };
    let eff_us = psoc_p50_us.unwrap_or(host_p50_us).max(0.001);
    let agg_bytes = bytes * hop_pairs.len() as u64;
    let agg_gbps_p50 = (agg_bytes as f64) / (eff_us * 1e3);

    Ok(RoceQualCaseReport {
        label,
        mode: if use_matrix {
            "send_recv_matrix"
        } else {
            "send_recv"
        },
        hops: hop_pairs.len(),
        bytes_per_hop: bytes,
        iters,
        slot_hits_delta,
        host_p50_us,
        host_min_us,
        host_max_us,
        psoc_p50_us,
        agg_gbps_p50,
        bit_diffs: 0,
    })
}

/// Runs a `ScaleUpRoceTransport<LiveScaleUpRdmaOps>` double-buffered `TxWqe`/`RxWqe`/`Cqe`
/// round-trip smoke check on hop `0 -> 1` (reusing the already-registered `33,792 B` slot!).
fn run_transport_smoke(
    hub: &std::sync::Arc<LiveScaleUpHub>,
    pre: &RocePreOpenReport,
    verify_transport: bool,
) -> Result<(), String> {
    let bytes = 33_792u64;
    let tx_span = slot_span(hub, 0, TX_SLOT_OFFSET, bytes)?;
    let rx_span = slot_span(hub, 1, RX_SLOT_OFFSET, bytes)?;
    let pat = fill_pattern(bytes as usize, 0xCAFE_BABE_0042);
    let poison = vec![0u8; bytes as usize];
    hub.upload_span(0, tx_span, &pat)?;
    hub.upload_span(1, rx_span, &poison)?;
    hub.register_rx_anchor(CardRank(1), BorderBank::ZERO, true, rx_span)?;

    let mut t0 = ScaleUpRoceTransport::<LiveScaleUpRdmaOps>::new(
        CardRank(0),
        pre,
        true,
        verify_transport,
        Duration::from_secs(10),
        hub.endpoint(CardRank(0))?,
    )?;
    let mut t1 = ScaleUpRoceTransport::<LiveScaleUpRdmaOps>::new(
        CardRank(1),
        pre,
        true,
        verify_transport,
        Duration::from_secs(10),
        hub.endpoint(CardRank(1))?,
    )?;
    let tag = TransferTag {
        step_seq: 1,
        lane_mask: 1,
        stage_hop: 0,
        kind: TransferKind::ForwardResidual,
    };
    let rx_tok = t1.begin_recv(CardRank(0), rx_span, tag, BorderBank::ZERO)?;
    let tx_tok = t0.begin_send(CardRank(1), tx_span, tag, BorderBank::ZERO)?;
    let _ = t0.finish_send(tx_tok)?;
    let _ = t1.finish_recv(rx_tok)?;
    let got = hub.download_span(1, rx_span)?;
    verify_exact_bytes("transport_smoke_33792B", "0->1", &pat, &got)?;
    Ok(())
}

/// Executes the full Flash-422B RoCEv2 qualification matrix on an already-opened [`LiveScaleUpHub`]
/// (live hardware OR deterministic offline `ExchangeGraph::replay`), guaranteeing clean drain and
/// teardown on both success and error (`AGENTS.md §6.6`).
// TODO(rusty-bends-overhaul): every border case fits within the 24-slot resident directory without
// eviction, validates 0 bit diffs against freshly seeded spans, and drains/closes the hub on exit.
pub fn run_qual_on_hub(
    hub: std::sync::Arc<LiveScaleUpHub>,
    cfg: &LiveRoceConfig,
    pre: &RocePreOpenReport,
    iters: usize,
    verify_transport: bool,
) -> Result<RoceQualSummary, String> {
    if iters == 0 {
        hub.abort();
        let _ = hub.close();
        return Err("run_qual_on_hub requires iters >= 1".into());
    }
    let n = cfg.module_ids.len();
    let run_result = (|| -> Result<Vec<RoceQualCaseReport>, String> {
        let mut cases = Vec::new();
        let mut seed = 0x1000_0000u64;

        // Phase A: single-hop `send_recv` across all 7 exact Flash-422B border payloads on hop 0->1.
        for &(name, bytes) in FLASH_BORDER_PAYLOADS {
            seed = seed.wrapping_add(0x1_0001);
            cases.push(run_border_case(
                &hub,
                format!("hop0->1_{name}"),
                false,
                &[(0, 1)],
                bytes,
                iters,
                seed,
            )?);
        }

        // Cover every remaining single pipeline hop (`1->2`, `2->3`, ...) while staying strictly
        // inside `MAX_LIVE_RESIDENT_SLOTS = 24` (`18` slots for 4 cards, `<= 20` for 8 cards).
        let extra_hop_sizes: &[(&str, u64)] = if n <= 4 {
            &[
                ("33792B_flash_3stream_T1", 33_792),
                ("10.0MiB_prefill_1stream_T1024", 10_485_760),
            ]
        } else {
            &[("33792B_flash_3stream_T1", 33_792)]
        };
        for hop in 1..(n - 1) {
            for &(name, bytes) in extra_hop_sizes {
                seed = seed.wrapping_add(0x1_0001);
                cases.push(run_border_case(
                    &hub,
                    format!("hop{hop}->{}_{name}", hop + 1),
                    false,
                    &[(hop, hop + 1)],
                    bytes,
                    iters,
                    seed,
                )?);
            }
        }

        // Phase B: simultaneous `(N - 1)`-hop pipeline wave (`send_recv_matrix`) across all 7 payloads.
        let chain_hops: Vec<(usize, usize)> = (0..(n - 1)).map(|h| (h, h + 1)).collect();
        for &(name, bytes) in FLASH_BORDER_PAYLOADS {
            seed = seed.wrapping_add(0x1_0001);
            cases.push(run_border_case(
                &hub,
                format!("matrix{}hop_{name}", chain_hops.len()),
                true,
                &chain_hops,
                bytes,
                iters,
                seed,
            )?);
        }

        // Phase C: `ScaleUpRoceTransport<LiveScaleUpRdmaOps>` WQE/CQE smoke (reuses 33,792 B slot).
        run_transport_smoke(&hub, pre, verify_transport)?;
        Ok(cases)
    })();

    let cases = match run_result {
        Ok(c) => c,
        Err(e) => {
            hub.abort();
            let _ = hub.close();
            return Err(e);
        }
    };

    let telemetry = hub.telemetry()?;
    if telemetry.slot_registrations as usize > MAX_LIVE_RESIDENT_SLOTS || telemetry.slot_evictions > 0
    {
        hub.abort();
        let _ = hub.close();
        return Err(format!(
            "resident slot budget exceeded: registrations={}, evictions={} (limit={})",
            telemetry.slot_registrations, telemetry.slot_evictions, MAX_LIVE_RESIDENT_SLOTS
        ));
    }
    hub.close()?;

    Ok(RoceQualSummary {
        sdk_rev: LIVE_SDK_REV,
        modules: cfg.module_ids.clone(),
        waiter: cfg.waiter,
        cases,
        transport_smoke_ok: true,
        total_bit_diffs: 0,
        telemetry,
        clean_teardown: true,
    })
}

/// Live CLI entry point for `--roce-border-qual`.
///
/// Validates all fail-closed prerequisites (`--nemochonk-net-fw`, HLS2 module topology,
/// `/dev/infiniband/uverbs*` access, pinned joined SCAL override) and closes Rattle via
/// `gaudium_base::before_a_card()` before opening any card. Never silently downgrades to
/// `HostMemory`.
pub fn run_roce_border_qual(args: &[String]) -> Result<(), String> {
    let parsed = parse_qual_args(args)?;
    if !parsed.allow_network_firmware {
        return Err(
            "refusing --roce-border-qual: scale-up RoCEv2 network firmware is off by default; pass --nemochonk-net-fw to opt in (never silently downgrading to HostMemory)".into(),
        );
    }
    let modules: Vec<u8> = match (&parsed.modules, &parsed.pci_cards) {
        (Some(mods), None) => mods.clone(),
        (None, Some(pci_csv)) => {
            let pcis = parse_pci_list(pci_csv)?;
            let resolved = resolve_pci_cards(&pcis)?;
            resolved
                .into_iter()
                .map(|c| {
                    c.module_id.ok_or_else(|| {
                        format!("card {} has no HLS2 module_id in sysfs", c.pci)
                    })
                })
                .collect::<Result<Vec<u8>, String>>()?
        }
        _ => return Err("internal error resolving --roce-border-qual module list".into()),
    };

    let mut cfg = LiveRoceConfig::new(modules.clone(), QUAL_EXCHANGE_HBM_BYTES);
    cfg.allow_network_firmware = parsed.allow_network_firmware;
    cfg.requested_kind = TransportKind::NicRawDb;
    cfg.waiter = ExchangeWaiter::ComputeEdma(0);
    cfg.stripe_cutoff_bytes = DEFAULT_LIVE_STRIPE_CUTOFF_BYTES;
    cfg.device_span_timestamps = true;
    cfg.scale = if modules.len() > 4 {
        ExchangeScale::QualifyFiveToEight
    } else {
        ExchangeScale::Standard
    };

    let uverbs_accessible =
        gaudium_card::synapse::preflight::scan_uverbs(Path::new("/dev")).accessible.len();
    let override_path = std::env::var_os("SCAL_CFG_OVERRIDE_PATH").ok_or_else(|| {
        "refusing --roce-border-qual: SCAL_CFG_OVERRIDE_PATH must point to pinned compute-net.json or mme-sram-net.json (never silently downgrading to HostMemory)".to_string()
    })?;
    let scal_override_bytes = Some(
        std::fs::read(&override_path)
            .map_err(|e| format!("read SCAL_CFG_OVERRIDE_PATH: {e}"))?,
    );

    // Fail-closed pre-open validation BEFORE starting LiveReporter or touching any card.
    let pre = cfg.validate_pre_open(uverbs_accessible, None, scal_override_bytes.as_deref())?;

    // Start live dashboard reporting before SCAL initialization (`AGENTS.md §6.2`).
    let live = LiveReporter::for_active_device(Path::new("roce-border-qual"));
    live.set_phase(
        "loading",
        format!("opening {} HLS2 card(s) for RoCEv2 border qual", modules.len()),
    );
    gaudium_base::before_a_card()?;

    let hub = LiveScaleUpHub::open_live(cfg.clone(), uverbs_accessible, None, scal_override_bytes)?;
    live.set_phase("running", "executing Flash-422B RoCEv2 border qual matrix");
    let summary = run_qual_on_hub(hub, &cfg, &pre, parsed.iters, parsed.verify_transport)?;
    live.set_phase("done", "RoCEv2 border qual complete and drained");
    print!("{}", summary.format_scorecard());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::multi_card::transport::roce::live::tests::ReplayExchangeExecutor;
    use g2cf_exec::runtime::collective::ownership::MME_SRAM_NET_CONFIG;

    fn sv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn parse_qual_args_validates_defaults_options_and_fail_closed_errors() {
        // Defaults: 4-card Flash chain [0, 2, 1, 3], opt-in flag OFF by default.
        let def = parse_qual_args(&[]).unwrap();
        assert_eq!(def.modules.as_deref(), Some(DEFAULT_QUAL_MODULES));
        assert_eq!(def.iters, DEFAULT_QUAL_ITERS);
        assert!(!def.allow_network_firmware);
        assert!(!def.verify_transport);

        // Full opt-in flags + explicit module IDs (also accepts `m0,m2,m1,m3` shorthand).
        let ok = parse_qual_args(&sv(&[
            "--nemochonk-net-fw",
            "--cards",
            "m0,m2,m1,m3",
            "--iters",
            "3",
            "--verify-transport",
        ]))
        .unwrap();
        assert!(ok.allow_network_firmware);
        assert!(ok.verify_transport);
        assert_eq!(ok.iters, 3);
        assert_eq!(ok.modules.as_deref(), Some(&[0, 2, 1, 3][..]));

        // PCI addresses parse cleanly without opening cards.
        let pci = parse_qual_args(&sv(&[
            "--nemochonk-net-fw",
            "--cards",
            "43:00.0,44:00.0,19:00.0,1a:00.0",
        ]))
        .unwrap();
        assert!(pci.modules.is_none());
        assert_eq!(pci.pci_cards.as_deref(), Some("43:00.0,44:00.0,19:00.0,1a:00.0"));

        // Fail-closed CLI rejections.
        assert!(parse_qual_args(&sv(&["--iters", "0"])).unwrap_err().contains(">= 1"));
        assert!(parse_qual_args(&sv(&["--cards", "0"])).unwrap_err().contains("2..=8"));
        assert!(parse_qual_args(&sv(&["--cards", "0,0"])).unwrap_err().contains("duplicate"));
        assert!(parse_qual_args(&sv(&["--cards", "0,8"])).unwrap_err().contains("0..8"));
        assert!(parse_qual_args(&sv(&["--bogus"])).unwrap_err().contains("unknown"));

        // Calling `run_roce_border_qual` without `--nemochonk-net-fw` fails closed immediately
        // before probing PCI sysfs, SCAL overrides, or opening any card.
        let err = run_roce_border_qual(&sv(&["--cards", "0,2,1,3"])).unwrap_err();
        assert!(err.contains("off by default") && err.contains("--nemochonk-net-fw"), "{err}");
        let err_pci = run_roce_border_qual(&sv(&[
            "--cards",
            "43:00.0,44:00.0,19:00.0,1a:00.0",
        ]))
        .unwrap_err();
        assert!(
            err_pci.contains("off by default") && err_pci.contains("--nemochonk-net-fw"),
            "{err_pci}"
        );
    }

    #[test]
    fn roce_border_qual_replays_all_flash_payloads_send_recv_and_matrix_exact() {
        let modules = vec![0u8, 2, 1, 3];
        let mut cfg = LiveRoceConfig::new(modules.clone(), QUAL_EXCHANGE_HBM_BYTES);
        cfg.allow_network_firmware = true;
        cfg.requested_kind = TransportKind::NicRawDb;
        cfg.waiter = ExchangeWaiter::ComputeEdma(0);
        cfg.device_span_timestamps = true;

        // Pre-open validation passes with pinned MME_SRAM_NET_CONFIG and 4 accessible uverbs.
        let pre = cfg
            .validate_pre_open(4, None, Some(MME_SRAM_NET_CONFIG))
            .unwrap();
        assert_eq!(pre.hop_ports.len(), 3);

        let (exec, _hbm, _corrupt) =
            ReplayExchangeExecutor::new(4, u64::from(QUAL_EXCHANGE_HBM_BYTES), true);
        let hub = LiveScaleUpHub::from_executor(cfg.clone(), exec).unwrap();

        let summary = run_qual_on_hub(hub, &cfg, &pre, 2, true).unwrap();
        assert!(summary.clean_teardown);
        assert!(summary.transport_smoke_ok);
        assert_eq!(summary.total_bit_diffs, 0);
        assert_eq!(summary.waiter, ExchangeWaiter::ComputeEdma(0));
        // 7 hop0->1 + 2*(2 extra hops) + 7 matrix3hop = 18 distinct cases <= 24 resident slots.
        assert_eq!(summary.cases.len(), 18);
        assert_eq!(summary.telemetry.slot_registrations, 18);
        assert_eq!(summary.telemetry.slot_evictions, 0);
        // 18 cases * 2 measured iterations + 1 transport smoke slot hit = 37 hits.
        assert_eq!(summary.telemetry.cached_slot_hits, 37);
        assert!(summary.telemetry.last_device_span_us.is_some());

        // Verify all 7 exact Flash-422B payload sizes ran in BOTH send_recv and send_recv_matrix.
        for &(_, bytes) in FLASH_BORDER_PAYLOADS {
            assert!(
                summary
                    .cases
                    .iter()
                    .any(|c| c.mode == "send_recv" && c.bytes_per_hop == bytes && c.bit_diffs == 0),
                "missing send_recv case for {bytes} B"
            );
            assert!(
                summary.cases.iter().any(|c| c.mode == "send_recv_matrix"
                    && c.hops == 3
                    && c.bytes_per_hop == bytes
                    && c.bit_diffs == 0
                    && c.psoc_p50_us.is_some()),
                "missing 3-hop send_recv_matrix case for {bytes} B"
            );
        }

        let card = summary.format_scorecard();
        assert!(card.contains("ROCE_BORDER_QUAL_OK"), "{card}");
        assert!(card.contains("slots=18/24") && card.contains("evictions=0"), "{card}");
        assert!(card.contains("16777216") && card.contains("33792"), "{card}");
    }

    #[test]
    fn roce_border_qual_detects_single_bit_corruption_and_drains_cleanly() {
        let modules = vec![0u8, 2];
        let mut cfg = LiveRoceConfig::new(modules, QUAL_EXCHANGE_HBM_BYTES);
        cfg.allow_network_firmware = true;
        cfg.requested_kind = TransportKind::NicRawDb;
        cfg.waiter = ExchangeWaiter::ComputeEdma(0);
        cfg.device_span_timestamps = true;
        let pre = cfg
            .validate_pre_open(2, None, Some(MME_SRAM_NET_CONFIG))
            .unwrap();

        let (exec, _hbm, corrupt_once) =
            ReplayExchangeExecutor::new(2, u64::from(QUAL_EXCHANGE_HBM_BYTES), true);
        // Flip 1 bit in card 1's RX slot on the very first transfer.
        *corrupt_once.lock().unwrap() = Some((1, (RX_SLOT_OFFSET + 128) as usize));
        let hub = LiveScaleUpHub::from_executor(cfg.clone(), exec).unwrap();

        let err = run_qual_on_hub(hub, &cfg, &pre, 1, false).unwrap_err();
        assert!(err.contains("bit mismatch at byte 128"), "{err}");
    }
}

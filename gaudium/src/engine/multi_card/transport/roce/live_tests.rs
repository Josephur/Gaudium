//! Deterministic offline hardware-packet-replay tests for [`super`] (`roce::live`) using
//! `g2cf_exec::runtime::collective::ExchangeGraph::replay` (zero card opens).

use super::*;
use crate::engine::multi_card::transport::{AsyncTransferToken, CardTransport};
use crate::engine::multi_card::transport::roce::{
    ScaleUpRoceTransport, NIC_WTD_AUTH_MAGIC, NIC_WTD_MIN_ABI_VERSION, NIC_WTD_REQUIRED_CAPS,
};
use g2cf_exec::{
    arena::Arena,
    runtime::collective::{
        ownership::{COMPUTE_NET_CONFIG, MME_SRAM_NET_CONFIG},
        ExchangeQueueStats,
    },
};

/// Deterministic offline executor backed directly by `g2cf_exec::runtime::collective::ExchangeGraph::replay`.
///
/// Compiles and replays the exact same Gaudi 2 QMAN/MME/eDMA/NIC packets, `WtdDesc` 3-port
/// descriptors, SM2 monitors/SOBs, and reversed wire arrival order as live silicon — without
/// opening any accelerator.
pub(in super::super) struct ReplayExchangeExecutor {
    memory: Vec<ExchangeMemory>,
    hbm: Arc<Mutex<Vec<Vec<u8>>>>,
    slots: BTreeMap<u8, ExchangePlan>,
    device_span_timestamps: bool,
    corrupt_once: Arc<Mutex<Option<(usize, usize)>>>,
    aborted: bool,
    closed: bool,
    tick_cursor: u32,
}

impl ReplayExchangeExecutor {
    pub(in super::super) fn new(
        world_size: usize,
        arena_bytes: u64,
        device_span_timestamps: bool,
    ) -> (Self, Arc<Mutex<Vec<Vec<u8>>>>, Arc<Mutex<Option<(usize, usize)>>>) {
        let base = 0x1001_6000_8000_0000u64;
        let alloc = Arena::hbm(base, arena_bytes).unwrap().backing();
        let mem_one = ExchangeMemory::offline_for_cards(alloc, world_size).unwrap();
        let memory = vec![mem_one; world_size];
        let hbm = Arc::new(Mutex::new(vec![
            vec![0u8; mem_one.hbm.bytes() as usize];
            world_size
        ]));
        let corrupt_once = Arc::new(Mutex::new(None));
        (
            Self {
                memory,
                hbm: Arc::clone(&hbm),
                slots: BTreeMap::new(),
                device_span_timestamps,
                corrupt_once: Arc::clone(&corrupt_once),
                aborted: false,
                closed: false,
                tick_cursor: 1_000,
            },
            hbm,
            corrupt_once,
        )
    }
}

impl ExchangeSessionExecutor for ReplayExchangeExecutor {
    fn memory(&self) -> &[ExchangeMemory] {
        &self.memory
    }

    fn register_slot(&mut self, slot: u8, plan: &ExchangePlan) -> Result<(), String> {
        let _ = build_pure_exchange_graphs(plan, &self.memory)?;
        self.slots.insert(slot, plan.clone());
        Ok(())
    }

    fn run_slot(&mut self, slot: u8) -> Result<ExchangeRunReport, String> {
        if self.aborted || self.closed {
            return Err("replay executor aborted or closed".into());
        }
        let plan = self
            .slots
            .get(&slot)
            .ok_or_else(|| format!("unregistered replay slot {slot}"))?;
        let graphs = build_pure_exchange_graphs(plan, &self.memory)?;
        let mut hbm = self.hbm.lock().unwrap();
        let t0 = Instant::now();
        ExchangeGraph::replay(&graphs, &self.memory, &mut hbm)
            .map_err(|e| format!("ExchangeGraph::replay(slot={slot}): {e}"))?;
        if let Some((card, off)) = self.corrupt_once.lock().unwrap().take() {
            hbm[card][off] ^= 0x01;
        }
        let drain = t0.elapsed().max(Duration::from_micros(7));
        let n = self.memory.len();
        let (device_span_ticks, device_entry_exit_ticks) = if self.device_span_timestamps {
            let mut spans = Vec::with_capacity(n);
            let mut pairs = Vec::with_capacity(n);
            for c in 0..n {
                let entry = self.tick_cursor.wrapping_add(c as u32 * 5);
                let delta = 324u32 + c as u32 * 3; // ~6.48 us at 50 MHz (20 ns/tick)
                let exit = entry.wrapping_add(delta);
                spans.push(u64::from(delta));
                pairs.push((entry, exit));
            }
            self.tick_cursor = self.tick_cursor.wrapping_add(500);
            (Some(spans), Some(pairs))
        } else {
            (None, None)
        };
        Ok(ExchangeRunReport {
            arm_duration: Duration::from_micros(4),
            pre_submit_check: Duration::from_micros(1),
            submit_to_drain: drain,
            post_audit: Duration::from_micros(3),
            clear_counters: Duration::from_micros(1),
            total: drain + Duration::from_micros(9),
            queue_stats: vec![
                ExchangeQueueStats {
                    submissions: 1,
                    empty_refills: 0,
                    peak_credits: 2,
                    peak_ring_bytes: 512,
                };
                n
            ],
            device_span_ticks,
            device_entry_exit_ticks,
        })
    }

    fn write_span(&mut self, card: usize, span: Span, bytes: &[u8]) -> Result<(), String> {
        let base = self.memory[card].hbm.address();
        let off = (span.address() - base) as usize;
        let len = span.bytes() as usize;
        if bytes.len() != len {
            return Err(format!("replay write_span len {} != {len}", bytes.len()));
        }
        let mut hbm = self.hbm.lock().unwrap();
        hbm[card][off..off + len].copy_from_slice(bytes);
        Ok(())
    }

    fn read_span(&mut self, card: usize, span: Span) -> Result<Vec<u8>, String> {
        let base = self.memory[card].hbm.address();
        let off = (span.address() - base) as usize;
        let len = span.bytes() as usize;
        let hbm = self.hbm.lock().unwrap();
        Ok(hbm[card][off..off + len].to_vec())
    }

    fn abort(&mut self) {
        self.aborted = true;
    }

    fn close(&mut self) -> Result<(), String> {
        self.closed = true;
        Ok(())
    }
}

fn valid_auth() -> ScaleUpFirmwareAuth {
    ScaleUpFirmwareAuth {
        magic: NIC_WTD_AUTH_MAGIC,
        abi_version: NIC_WTD_MIN_ABI_VERSION,
        capability_bits: NIC_WTD_REQUIRED_CAPS,
        readback_sha384: [0x5A; 48],
        readback_matched: true,
    }
}

#[test]
fn live_roce_config_pre_open_validates_all_fail_closed_prerequisites() {
    let auth = valid_auth();
    let mut cfg = LiveRoceConfig::new(vec![0, 2, 1, 3], 64 << 20);
    assert!(!cfg.allow_network_firmware, "network firmware MUST be off by default");
    assert_eq!(cfg.waiter, ExchangeWaiter::ComputeEdma(0));
    assert_eq!(MAX_LIVE_EXCHANGE_BYTES, 16 << 20);

    // 1. Off by default -> refused before opening any card.
    assert!(
        cfg.validate_pre_open(8, Some(&auth), Some(MME_SRAM_NET_CONFIG))
            .unwrap_err()
            .contains("off by default")
    );

    cfg.allow_network_firmware = true;

    // 2. Missing uverbs -> refused.
    assert!(
        cfg.validate_pre_open(0, Some(&auth), Some(MME_SRAM_NET_CONFIG))
            .unwrap_err()
            .contains("uverbs")
    );

    // 3. Missing firmware auth -> refused.
    assert!(
        cfg.validate_pre_open(8, None, Some(MME_SRAM_NET_CONFIG))
            .unwrap_err()
            .contains("nic-up-wtd")
    );

    // 4. Unsupported waiter (Tpc(0), ComputeEdma(1)) -> refused pre-open.
    for bad_waiter in [ExchangeWaiter::Tpc(0), ExchangeWaiter::ComputeEdma(1)] {
        let mut c = cfg.clone();
        c.waiter = bad_waiter;
        assert!(c
            .validate_pre_open(8, Some(&auth), Some(MME_SRAM_NET_CONFIG))
            .unwrap_err()
            .contains("unsupported live ExchangeWaiter"));
    }

    // 5. Invalid SCAL override (stock / missing nic_scaleup) -> refused pre-open.
    assert!(
        cfg.validate_pre_open(8, Some(&auth), Some(b"[]"))
            .unwrap_err()
            .contains("SCAL exchange ownership conflict")
    );

    // 6. Lease size < 2 MiB or unaligned -> refused.
    let mut small_cfg = cfg.clone();
    small_cfg.exchange_hbm_bytes = 1 << 20;
    assert!(small_cfg
        .validate_pre_open(8, Some(&auth), Some(MME_SRAM_NET_CONFIG))
        .is_err());

    // 7. Valid MME_SRAM_NET_CONFIG (compact=true) and COMPUTE_NET_CONFIG (compact=false) pass
    //    and match HLS2 crossed pair 0<->2; COMBINED_NET_CONFIG is refused by joined allowlist.
    assert!(verify_joined_scal_override(4, MME_SRAM_NET_CONFIG).unwrap());
    assert!(!verify_joined_scal_override(4, COMPUTE_NET_CONFIG).unwrap());
    assert!(
        verify_joined_scal_override(
            4,
            g2cf_exec::runtime::collective::ownership::COMBINED_NET_CONFIG
        )
        .unwrap_err()
        .contains("compute-net.json or mme-sram-net.json")
    );
    for json in [MME_SRAM_NET_CONFIG, COMPUTE_NET_CONFIG] {
        let rep = cfg
            .validate_pre_open(8, Some(&auth), Some(json))
            .unwrap();
        assert_eq!(rep.world_size, 4);
        assert_eq!(rep.hop_ports[0], ([10, 11, 12], [16, 17, 18]));
    }
}

#[test]
fn checked_exchange_span_enforces_rattle_hbm_bounds_16mib_cap_and_alignment() {
    let alloc = Arena::hbm(0x1001_6000_8000_0000, 64 << 20).unwrap().backing();
    let mem = ExchangeMemory::offline_for_cards(alloc, 4).unwrap();
    let base = mem.hbm.address();

    // Flash-422B decode (10 KiB, 40 KiB), prefill T=1,024 (10.0 MiB), and exact 16 MiB cap pass!
    for &bytes in &[10_240u64, 33_792, 40_960, 10_485_760, MAX_LIVE_EXCHANGE_BYTES] {
        let sp = CardSpan::checked_hbm(base, 1, 0, bytes).unwrap();
        let sdk_sp = checked_exchange_span(sp, &mem).unwrap();
        assert_eq!(sdk_sp.bytes(), bytes);
    }

    // 16 MiB + 16 B exceeds MAX_EXCHANGE_BYTES -> fail closed!
    let over = CardSpan::checked_hbm(base, 1, 0, MAX_LIVE_EXCHANGE_BYTES + 16).unwrap();
    assert!(checked_exchange_span(over, &mem)
        .unwrap_err()
        .contains("MAX_EXCHANGE_BYTES"));

    // Unaligned length (not multiple of 16) -> fail closed!
    let unaligned = CardSpan::checked_hbm(base, 1, 0, 10_248).unwrap();
    assert!(checked_exchange_span(unaligned, &mem)
        .unwrap_err()
        .contains("16-byte aligned"));

    // Address in protected first 128 MiB -> fail closed!
    let low = CardSpan {
        device_addr: 0x1001_6000_0000_4000,
        buffer_id: 1,
        offset: 0,
        bytes: 4096,
    };
    assert!(checked_exchange_span(low, &mem).is_err());

    // Address overlapping private dummy_tx (inside 1 MiB prefix below mem.hbm) -> fail closed!
    let prefix = CardSpan::checked_hbm(mem.dummy_tx.address(), 1, 0, 64).unwrap();
    assert!(checked_exchange_span(prefix, &mem).is_err());
}

#[test]
fn live_roce_backend_replays_flash_decode_10k_40k_and_prefill_10mib_and_16mib_exact() {
    // 4-card Flash-422B topology with crossed pair 0<->2 and ComputeEdma(0) waiter on SM2 row 642!
    let mut cfg = LiveRoceConfig::new(vec![0, 2, 1, 3], 64 << 20);
    cfg.allow_network_firmware = true;
    cfg.waiter = ExchangeWaiter::ComputeEdma(0);
    cfg.device_span_timestamps = true;

    let auth = valid_auth();
    let report = cfg
        .validate_pre_open(8, Some(&auth), Some(MME_SRAM_NET_CONFIG))
        .unwrap();

    // Arena: 1 MiB prefix + 72 MiB application HBM (fits 2 banks x 16 MiB TX + 2 banks x 16 MiB RX).
    let (exec, hbm, _) = ReplayExchangeExecutor::new(4, 73 << 20, true);
    let hub = LiveScaleUpHub::from_executor(cfg, exec).unwrap();
    let base = hub.memory()[0].hbm.address();

    let bank_stride: u64 = 16 << 20; // exact 16 MiB per bank!
    let rx_base_off: u64 = 0;
    let tx_base_off: u64 = 2 * bank_stride; // 32 MiB offset -> strictly disjoint from RX!
    for rank in 0..4 {
        for bank in [BorderBank::ZERO, BorderBank::ONE] {
            let off = rx_base_off + bank.index() as u64 * bank_stride;
            let anchor = CardSpan::checked_hbm(base + off, 1, off, bank_stride).unwrap();
            hub.register_rx_anchor(CardRank(rank), bank, false, anchor).unwrap();
            hub.register_rx_anchor(CardRank(rank), bank, true, anchor).unwrap();
        }
    }

    // Exercise Flash-422B decode (10 KiB, 40 KiB), T=1,024 prefill (10.0 MiB), AND max 16.0 MiB!
    let test_sizes: &[(usize, TransferKind)] = &[
        (10_240, TransferKind::ForwardResidual),      // 10 KiB decode T=1
        (40_960, TransferKind::ForwardResidual),      // 40 KiB decode T=4 MTP verify
        (10_485_760, TransferKind::ForwardTile),      // 10.0 MiB prefill T=1,024
        (16 << 20, TransferKind::ForwardTile),        // 16.0 MiB exact MAX_EXCHANGE_BYTES cap
    ];

    for (case_idx, &(bytes, kind)) in test_sizes.iter().enumerate() {
        let bank = BorderBank::from_seq(case_idx as u64);
        let payload: Vec<u8> = (0..bytes)
            .map(|i| ((i.wrapping_mul(37) ^ (case_idx * 101 + 19)) & 0xff) as u8)
            .collect();
        let rx_off = rx_base_off + bank.index() as u64 * bank_stride;
        let tx_off = tx_base_off + bank.index() as u64 * bank_stride;

        // Seed rank 0 TX buffer in synthetic HBM.
        {
            let mut mem = hbm.lock().unwrap();
            mem[0][tx_off as usize..tx_off as usize + bytes].copy_from_slice(&payload);
        }

        // Drive all 4 ranks concurrently through ScaleUpRoceTransport<LiveScaleUpRdmaOps>!
        std::thread::scope(|sc| {
            let mut joins = Vec::new();
            for rank in 0..4 {
                let hub_c = Arc::clone(&hub);
                let rep_c = report.clone();
                let hbm_c = Arc::clone(&hbm);
                let want = payload.clone();
                joins.push(sc.spawn(move || {
                    let ops = hub_c.endpoint(CardRank(rank)).unwrap();
                    let mut tr = ScaleUpRoceTransport::new(
                        CardRank(rank),
                        &rep_c,
                        true,
                        false,
                        Duration::from_secs(10),
                        ops,
                    )
                    .unwrap();
                    let rx_span = CardSpan::checked_hbm(base + rx_off, 1, rx_off, bytes as u64).unwrap();
                    let tx_span = CardSpan::checked_hbm(base + tx_off, 1, tx_off, bytes as u64).unwrap();
                    if rank > 0 {
                        let tag = TransferTag {
                            step_seq: 100 + case_idx as u64,
                            lane_mask: 1,
                            stage_hop: (rank - 1) as u16,
                            kind,
                        };
                        let tok = tr.begin_recv(CardRank(rank - 1), rx_span, tag, bank).unwrap();
                        let timing = tr.finish_recv(tok).unwrap();
                        assert_eq!(timing.bytes, bytes as u64);
                        assert!(timing.dma_us > 0.0);
                        let mut mem = hbm_c.lock().unwrap();
                        assert_eq!(
                            &mem[rank][rx_off as usize..rx_off as usize + bytes],
                            &want[..],
                            "rank {rank} byte mismatch at size={bytes}"
                        );
                        // Forward received bytes to this rank's TX buffer for next hop.
                        if rank < 3 {
                            mem[rank].copy_within(
                                rx_off as usize..rx_off as usize + bytes,
                                tx_off as usize,
                            );
                        }
                    }
                    if rank < 3 {
                        let tag = TransferTag {
                            step_seq: 100 + case_idx as u64,
                            lane_mask: 1,
                            stage_hop: rank as u16,
                            kind,
                        };
                        let tok: AsyncTransferToken =
                            tr.begin_send(CardRank(rank + 1), tx_span, tag, bank).unwrap();
                        let timing = tr.finish_send(tok).unwrap();
                        assert_eq!(timing.bytes, bytes as u64);
                    }
                }));
            }
            for j in joins {
                j.join().unwrap();
            }
        });
    }

    // Verify ExchangeRunReport telemetry + 50 MHz PSOC device spans + resident slot caching!
    let tel = hub.telemetry().unwrap();
    assert_eq!(tel.runs, 12, "4 sizes x 3 hops = 12 wire runs");
    assert_eq!(tel.slot_registrations, 12);
    assert_eq!(tel.cached_slot_hits, 0);
    assert!(tel.last_report.is_some());
    assert_eq!(tel.last_device_span_us.as_ref().unwrap().len(), 4);

    // Re-running the exact same 10 KiB hop must hit the cached nic-up-prog directory slot (0 new regs)!
    let mut t0 = ScaleUpRoceTransport::new(
        CardRank(0),
        &report,
        true,
        false,
        Duration::from_secs(5),
        hub.endpoint(CardRank(0)).unwrap(),
    )
    .unwrap();
    let mut t1 = ScaleUpRoceTransport::new(
        CardRank(1),
        &report,
        true,
        false,
        Duration::from_secs(5),
        hub.endpoint(CardRank(1)).unwrap(),
    )
    .unwrap();
    let tag = TransferTag {
        step_seq: 500,
        lane_mask: 1,
        stage_hop: 0,
        kind: TransferKind::ForwardResidual,
    };
    let tx_s = CardSpan::checked_hbm(base + tx_base_off, 1, tx_base_off, 10_240).unwrap();
    let rx_s = CardSpan::checked_hbm(base + rx_base_off, 1, rx_base_off, 10_240).unwrap();
    let s_tok = t0.begin_send(CardRank(1), tx_s, tag, BorderBank::ZERO).unwrap();
    t0.finish_send(s_tok).unwrap();
    assert!(t1.ready(CardRank(0), tag).unwrap());
    let r_tok = t1.begin_recv(CardRank(0), rx_s, tag, BorderBank::ZERO).unwrap();
    t1.finish_recv(r_tok).unwrap();

    let tel2 = hub.telemetry().unwrap();
    assert_eq!(tel2.runs, 13);
    assert_eq!(tel2.slot_registrations, 12);
    assert_eq!(tel2.cached_slot_hits, 1, "steady-state repeat must hit cached resident slot");

    // Clean idempotent close drains and releases the owner thread.
    t0.close().unwrap();
    t1.close().unwrap();
    hub.close().unwrap();
}

#[test]
fn live_roce_send_recv_matrix_executes_all_three_pipeline_hops_in_one_launch() {
    let mut cfg = LiveRoceConfig::new(vec![0, 1, 2, 3], 32 << 20);
    cfg.allow_network_firmware = true;
    cfg.waiter = ExchangeWaiter::ComputeEdma(0);
    cfg.device_span_timestamps = true;

    let (exec, hbm, _) = ReplayExchangeExecutor::new(4, 33 << 20, true);
    let hub = LiveScaleUpHub::from_executor(cfg, exec).unwrap();
    let base = hub.memory()[0].hbm.address();

    let bytes = 40_960usize; // 40 KiB MTP-3 verify step across all 3 hops simultaneously!
    let tx_off = 0u64;
    let rx_off = 1 << 20;

    let mut expected = Vec::new();
    {
        let mut mem = hbm.lock().unwrap();
        for src in 0..3usize {
            let buf: Vec<u8> = (0..bytes)
                .map(|i| ((i.wrapping_mul(19) ^ (src * 73 + 11)) & 0xff) as u8)
                .collect();
            mem[src][tx_off as usize..tx_off as usize + bytes].copy_from_slice(&buf);
            expected.push(buf);
        }
    }

    let transfers: Vec<BorderTransfer> = (0..3usize)
        .map(|hop| BorderTransfer {
            src_rank: CardRank(hop),
            dst_rank: CardRank(hop + 1),
            src_span: CardSpan::checked_hbm(base + tx_off, 1, tx_off, bytes as u64).unwrap(),
            dst_span: CardSpan::checked_hbm(base + rx_off, 1, rx_off, bytes as u64).unwrap(),
        })
        .collect();

    let rep1 = hub.execute_border_matrix(&transfers).unwrap();
    assert_eq!(rep1.queue_stats.len(), 4);
    assert_eq!(rep1.device_span_ticks.as_ref().unwrap().len(), 4);
    assert!(rep1.format_host_line().contains("drain_us="));

    {
        let mem = hbm.lock().unwrap();
        for hop in 0..3usize {
            assert_eq!(
                &mem[hop + 1][rx_off as usize..rx_off as usize + bytes],
                &expected[hop][..],
                "matrix hop {hop} -> {} payload mismatch",
                hop + 1
            );
        }
    }

    // Second launch with identical shapes hits the cached slot!
    let _rep2 = hub.execute_border_matrix(&transfers).unwrap();
    let tel = hub.telemetry().unwrap();
    assert_eq!(tel.runs, 2);
    assert_eq!(tel.slot_registrations, 1);
    assert_eq!(tel.cached_slot_hits, 1);
    assert_eq!(tel.total_bytes, 2 * 3 * bytes as u64);

    hub.close().unwrap();
}

#[test]
fn live_roce_verify_integrity_detects_single_bit_corruption_and_aborts_cleanly() {
    let mut cfg = LiveRoceConfig::new(vec![0, 1], 8 << 20);
    cfg.allow_network_firmware = true;
    cfg.waiter = ExchangeWaiter::ComputeEdma(0);
    let auth = valid_auth();
    let report = cfg
        .validate_pre_open(4, Some(&auth), Some(COMPUTE_NET_CONFIG))
        .unwrap();

    let (exec, hbm, corrupt_once) = ReplayExchangeExecutor::new(2, 9 << 20, false);
    let hub = LiveScaleUpHub::from_executor(cfg, exec).unwrap();
    let base = hub.memory()[0].hbm.address();

    let rx_off = 0u64;
    let tx_off = 1 << 20;
    let bytes = 10_240u64;
    hub.register_rx_anchor(
        CardRank(1),
        BorderBank::ZERO,
        true,
        CardSpan::checked_hbm(base + rx_off, 1, rx_off, bytes).unwrap(),
    )
    .unwrap();
    {
        let mut mem = hbm.lock().unwrap();
        for (i, b) in mem[0][tx_off as usize..tx_off as usize + bytes as usize]
            .iter_mut()
            .enumerate()
        {
            *b = (i as u8).wrapping_mul(13).wrapping_add(7);
        }
    }
    *corrupt_once.lock().unwrap() = Some((1, rx_off as usize + 123));

    let mut t0 = ScaleUpRoceTransport::new(
        CardRank(0),
        &report,
        true,
        true,
        Duration::from_secs(5),
        hub.endpoint(CardRank(0)).unwrap(),
    )
    .unwrap();
    let mut t1 = ScaleUpRoceTransport::new(
        CardRank(1),
        &report,
        true,
        true,
        Duration::from_secs(5),
        hub.endpoint(CardRank(1)).unwrap(),
    )
    .unwrap();

    let tag = TransferTag {
        step_seq: 77,
        lane_mask: 1,
        stage_hop: 0,
        kind: TransferKind::ForwardResidual,
    };
    let tx_s = CardSpan::checked_hbm(base + tx_off, 1, tx_off, bytes).unwrap();
    let rx_s = CardSpan::checked_hbm(base + rx_off, 1, rx_off, bytes).unwrap();
    let s_tok = t0.begin_send(CardRank(1), tx_s, tag, BorderBank::ZERO).unwrap();
    t0.finish_send(s_tok).unwrap();
    let r_tok = t1.begin_recv(CardRank(0), rx_s, tag, BorderBank::ZERO).unwrap();
    let err = t1.finish_recv(r_tok).unwrap_err();
    assert!(err.contains("integrity checksum mismatch"), "{err}");

    // Hub is now aborted; subsequent border sends must fail closed.
    let err2 = hub
        .execute_border_matrix(&[BorderTransfer {
            src_rank: CardRank(0),
            dst_rank: CardRank(1),
            src_span: tx_s,
            dst_span: rx_s,
        }])
        .unwrap_err();
    assert!(err2.contains("aborted"), "{err2}");

    t0.close().unwrap();
    t1.close().unwrap();
}

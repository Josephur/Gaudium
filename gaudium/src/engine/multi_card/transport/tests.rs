//! Tests of the transports between cards, in host memory.

use super::*;
use std::sync::Arc;

#[test]
fn transport_reports_the_revision_of_all_three_locked_sdk_crates() {
    let lock = include_str!("../../../../Cargo.lock");
    let source = "git+https://github.com/Josephur/G2CFirm-SDK";
    let pinned = format!(r#"source = "{source}?rev={LIVE_SDK_REV}#{LIVE_SDK_REV}""#);
    let mut count = 0;
    for line in lock.lines().filter(|line| line.contains(source)) {
        assert_eq!(line, pinned);
        count += 1;
    }
    assert_eq!(count, 3);
}

#[test]
fn card_span_enforces_first_128m_guard_and_nonzero_bounds() {
    let safe = HBM_BASE + HBM_GUARD_BYTES;
    assert!(CardSpan::checked_hbm(safe, 0, 0, 33_792).is_ok());
    // Protected first 128 MiB MUST be rejected.
    assert!(CardSpan::checked_hbm(HBM_BASE, 0, 0, 64).is_err());
    assert!(CardSpan::checked_hbm(safe - 4096, 0, 0, 8192).is_err());
    // Zero length and overflow rejected.
    assert!(CardSpan::checked_hbm(safe, 0, 0, 0).is_err());
    assert!(CardSpan::checked_hbm(u64::MAX - 16, 0, 0, 64).is_err());
}

#[test]
fn transport_config_keeps_network_firmware_off_by_default() {
    let def = TransportConfig::default();
    assert!(!def.allow_network_firmware);
    assert_eq!(def.validate(1).unwrap(), TransportKind::SingleCard);
    assert_eq!(def.validate(4).unwrap(), TransportKind::HostMemory);

    for net in [TransportKind::NicRawDb, TransportKind::NicWtd] {
        let mut cfg = TransportConfig { kind: net, ..Default::default() };
        assert!(cfg.validate(4).unwrap_err().contains("off by default"));
        cfg.allow_network_firmware = true;
        assert_eq!(cfg.validate(4).unwrap(), net);
    }
}

#[test]
fn host_memory_transport_moves_34k_and_tile_spans_across_four_cards_exact() {
    // Build a 4-card chain: 0 -> 1 -> 2 -> 3 and feedback 3 -> 0.
    let mut rings = Vec::new();
    for _ in 0..4 {
        rings.push(ShmRingMapping::new_heap(2, 1 << 20).unwrap());
    }
    let mut endpoints: Vec<_> = (0..4)
        .map(|r| {
            let mut tx = BTreeMap::new();
            let mut rx = BTreeMap::new();
            tx.insert(CardRank((r + 1) % 4), Arc::clone(&rings[r]));
            rx.insert(CardRank((r + 3) % 4), Arc::clone(&rings[(r + 3) % 4]));
            let mut mem = MockCardMemory::default();
            mem.buffers.insert(0, vec![0u8; 1 << 20]);
            HostMemoryTransport::new(CardRank(r), 4, Duration::from_secs(2), mem, tx, rx)
        })
        .collect();

    // Seed rank 0 with a 33,792-byte Flash residual vector and propagate across 3 hops.
    let payload: Vec<u8> = (0..33_792usize).map(|i| ((i * 37 + 13) & 0xff) as u8).collect();
    endpoints[0].io_mut().buffers.get_mut(&0).unwrap()[..payload.len()]
        .copy_from_slice(&payload);

    let span = CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, payload.len() as u64).unwrap();

    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (rank, mut ep) in endpoints.into_iter().enumerate() {
            let want = payload.clone();
            handles.push(s.spawn(move || {
                let tag_fwd = |hop: u16| TransferTag {
                    step_seq: 42,
                    lane_mask: 0b1,
                    stage_hop: hop,
                    kind: TransferKind::ForwardResidual,
                };
                if rank > 0 {
                    ep.recv(CardRank(rank - 1), span, tag_fwd((rank - 1) as u16))
                        .unwrap();
                }
                if rank < 3 {
                    ep.send(CardRank(rank + 1), span, tag_fwd(rank as u16))
                        .unwrap();
                } else {
                    assert_eq!(&ep.io_mut().buffers[&0][..want.len()], &want[..]);
                }
                ep.close().unwrap();
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[test]
fn host_memory_transport_tag_mismatch_and_abort_fail_closed() {
    let ring = ShmRingMapping::new_heap(2, 65_536).unwrap();
    let mut tx_map = BTreeMap::new();
    tx_map.insert(CardRank(1), Arc::clone(&ring));
    let mut rx_map = BTreeMap::new();
    rx_map.insert(CardRank(0), Arc::clone(&ring));

    let mut m0 = MockCardMemory::default();
    m0.buffers.insert(0, vec![0xAB; 4096]);
    let mut m1 = MockCardMemory::default();
    m1.buffers.insert(0, vec![0u8; 4096]);

    let mut t0 = HostMemoryTransport::new(CardRank(0), 2, Duration::from_millis(200), m0, tx_map, BTreeMap::new());
    let mut t1 = HostMemoryTransport::new(CardRank(1), 2, Duration::from_millis(200), m1, BTreeMap::new(), rx_map);

    let span = CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, 4096).unwrap();
    let tag_a = TransferTag { step_seq: 1, lane_mask: 1, stage_hop: 0, kind: TransferKind::ForwardResidual };
    let tag_b = TransferTag { step_seq: 2, lane_mask: 1, stage_hop: 0, kind: TransferKind::ForwardResidual };

    t0.send(CardRank(1), span, tag_a).unwrap();
    let err = t1.recv(CardRank(0), span, tag_b).unwrap_err();
    assert!(err.contains("mismatch"), "{err}");
    // Ring is now aborted so subsequent calls fail immediately without hanging.
    assert!(t0.send(CardRank(1), span, tag_b).unwrap_err().contains("aborted"));
}

#[cfg(target_os = "linux")]
#[test]
fn linux_memfd_ring_roundtrips_attached_descriptor() {
    use std::os::fd::AsRawFd;
    let (tx_ring, fd) = ShmRingMapping::create_memfd("nc_test", 2, 65_536).unwrap();
    let rx_ring = ShmRingMapping::attach_memfd(fd.as_raw_fd(), 2, 65_536).unwrap();

    let mut tx_map = BTreeMap::new();
    tx_map.insert(CardRank(1), tx_ring);
    let mut rx_map = BTreeMap::new();
    rx_map.insert(CardRank(0), rx_ring);

    let mut m0 = MockCardMemory::default();
    m0.buffers.insert(0, (0..33_792usize).map(|i| (i % 251) as u8).collect());
    let mut m1 = MockCardMemory::default();
    m1.buffers.insert(0, vec![0u8; 33_792]);

    let mut t0 = HostMemoryTransport::new(CardRank(0), 2, Duration::from_secs(1), m0, tx_map, BTreeMap::new());
    let mut t1 = HostMemoryTransport::new(CardRank(1), 2, Duration::from_secs(1), m1, BTreeMap::new(), rx_map);

    let span = CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, 33_792).unwrap();
    let tag = TransferTag { step_seq: 7, lane_mask: 3, stage_hop: 0, kind: TransferKind::ForwardResidual };
    t0.send(CardRank(1), span, tag).unwrap();
    t1.recv(CardRank(0), span, tag).unwrap();
    assert_eq!(t0.io_mut().buffers[&0], t1.io_mut().buffers[&0]);
    drop(fd);
}

#[test]
fn per_transfer_integrity_check_passes_exact_and_aborts_on_single_bit_flip() {
    let ring = ShmRingMapping::new_heap(2, 65_536).unwrap();
    let mut tx_map = BTreeMap::new();
    tx_map.insert(CardRank(1), Arc::clone(&ring));
    let mut rx_map = BTreeMap::new();
    rx_map.insert(CardRank(0), Arc::clone(&ring));

    let mut m0 = MockCardMemory::default();
    m0.buffers.insert(0, (0..33_792usize).map(|i| ((i * 37) & 0xff) as u8).collect());
    let mut m1 = MockCardMemory::default();
    m1.buffers.insert(0, vec![0u8; 33_792]);

    let mut t0 = HostMemoryTransport::new(
        CardRank(0),
        2,
        Duration::from_secs(1),
        m0,
        tx_map,
        BTreeMap::new(),
    )
    .with_integrity_check(true);
    let mut t1 = HostMemoryTransport::new(
        CardRank(1),
        2,
        Duration::from_secs(1),
        m1,
        BTreeMap::new(),
        rx_map,
    )
    .with_integrity_check(true);

    let span = CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + 4096, 0, 0, 33_792).unwrap();
    let tag1 = TransferTag { step_seq: 1, lane_mask: 1, stage_hop: 0, kind: TransferKind::ForwardResidual };
    t0.send(CardRank(1), span, tag1).unwrap();
    t1.recv(CardRank(0), span, tag1).unwrap();
    assert_eq!(t0.io_mut().buffers[&0], t1.io_mut().buffers[&0]);

    // Now flip 1 bit in transit inside slot 1 and verify recv fails closed and aborts the ring!
    let tag2 = TransferTag { step_seq: 2, lane_mask: 1, stage_hop: 0, kind: TransferKind::ForwardResidual };
    t0.send(CardRank(1), span, tag2).unwrap();
    unsafe {
        let slot_bytes = ring.slot_payload_mut(1, 33_792);
        slot_bytes[17_000] ^= 0x01;
    }
    let err = t1.recv(CardRank(0), span, tag2).unwrap_err();
    assert!(err.contains("integrity checksum mismatch"), "{err}");
    assert!(ring.is_aborted(), "integrity failure must abort the link immediately");
}

#[test]
fn firmware_175_exchange_schedule_and_resident_bank_enforce_all_limits() {
    use super::super::describe::ExchangeOp;

    // Build a valid 184-exchange AllGather schedule (e.g., 92 blocks x 2 exchanges) + 1 trailing signal.
    let mut slots = Vec::with_capacity(185);
    for k in 0..184usize {
        let b = (k & 1) as u8;
        slots.push(ExchangeSlotSpec {
            op: ExchangeOp::AllGather,
            payload_bytes: 2816,
            send_buf_slot: b,
            recv_buf_slot: b,
            signal_only: false,
        });
    }
    slots.push(ExchangeSlotSpec {
        op: ExchangeOp::AllGather,
        payload_bytes: 0,
        send_buf_slot: 0,
        recv_buf_slot: 0,
        signal_only: true,
    });
    let sched = ProgramExchangeSchedule::build(4, slots.clone()).unwrap();
    assert_eq!(sched.slots.len(), 185);

    // Violating ping-pong k+1 overwrite safety MUST fail closed.
    let bad_ping = vec![
        ExchangeSlotSpec { op: ExchangeOp::AllGather, payload_bytes: 2816, send_buf_slot: 0, recv_buf_slot: 0, signal_only: false },
        ExchangeSlotSpec { op: ExchangeOp::AllGather, payload_bytes: 2816, send_buf_slot: 0, recv_buf_slot: 1, signal_only: false },
    ];
    assert!(ProgramExchangeSchedule::build(4, bad_ping).unwrap_err().contains("alternating"));

    // Non-canonical AllReduce MUST fail closed.
    let bad_reduce = vec![ExchangeSlotSpec {
        op: ExchangeOp::AllReduce { fixed_rank_order: false },
        payload_bytes: 2816,
        send_buf_slot: 0,
        recv_buf_slot: 0,
        signal_only: false,
    }];
    assert!(ProgramExchangeSchedule::build(4, bad_reduce).unwrap_err().contains("fixed_rank_order"));

    // > 512 exchanges MUST fail closed.
    let too_many: Vec<_> = (0..=MAX_EXCHANGES_PER_PROGRAM)
        .map(|k| ExchangeSlotSpec {
            op: ExchangeOp::AllGather,
            payload_bytes: 1024,
            send_buf_slot: (k & 1) as u8,
            recv_buf_slot: (k & 1) as u8,
            signal_only: false,
        })
        .collect();
    assert!(ProgramExchangeSchedule::build(4, too_many).unwrap_err().contains("hardware limit"));

    // Resident bank allows up to 24 programs, refuses 25th, and refuses mutation while in flight!
    let mut bank = ResidentExchangeBank::new();
    for id in 0..MAX_RESIDENT_PROGRAMS_PER_CARD as u64 {
        bank.register(id, sched.clone()).unwrap();
    }
    assert!(bank.register(999, sched.clone()).unwrap_err().contains("full"));
    let _ = bank.begin_launch(0).unwrap();
    assert!(bank.unregister(1).unwrap_err().contains("in flight"));
    assert!(bank.register(0, sched.clone()).unwrap_err().contains("in flight"));
    bank.finish_launch().unwrap();
    assert!(bank.is_idle());
    assert!(bank.unregister(1).unwrap().is_some());
    bank.register(999, sched).unwrap();
    assert_eq!(bank.len(), MAX_RESIDENT_PROGRAMS_PER_CARD);
}

#[test]
fn host_collective_group_four_card_all_gather_broadcast_and_canonical_reduce() {
    let world = 4usize;
    let shard_bytes = 2048u64;
    let gathered_bytes = shard_bytes * world as u64;
    let arena = ShmCollectiveArena::new_heap(world, 4096).unwrap();

    let handles: Vec<_> = (0..world)
        .map(|rank| {
            let ar = Arc::clone(&arena);
            std::thread::spawn(move || -> Result<(), String> {
                let mut mem = MockCardMemory::default();
                let local_pat: Vec<u8> = (0..shard_bytes as usize)
                    .map(|i| (((rank + 1) * 53 + i * 17) & 0xff) as u8)
                    .collect();
                let f32_vals: Vec<f32> = (0..64)
                    .map(|i| {
                        // Deliberately non-associative magnitudes across ranks to prove
                        // canonical (((r0 + r1) + r2) + r3) bit-identity across all cards!
                        match rank {
                            0 => 1.0e7f32 + i as f32,
                            1 => 0.125f32 * (i as f32 + 1.0),
                            2 => -1.0e7f32,
                            _ => 0.25f32 * (i as f32 + 1.0),
                        }
                    })
                    .collect();
                let f32_bytes: Vec<u8> =
                    f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                let bf16_bytes: Vec<u8> = (0..64)
                    .flat_map(|i| {
                        crate::fp8::f32_to_bf16_rne(
                            (rank as f32 + 1.0) * 0.5 + (i as f32) * 0.0625,
                        )
                        .to_le_bytes()
                    })
                    .collect();

                mem.buffers.insert(0, local_pat);
                mem.buffers.insert(1, vec![0u8; gathered_bytes as usize]);
                mem.buffers.insert(2, if rank == 2 { vec![0xAB; 512] } else { vec![0u8; 512] });
                mem.buffers.insert(3, f32_bytes);
                mem.buffers.insert(4, vec![0u8; 256]);
                mem.buffers.insert(5, bf16_bytes);
                mem.buffers.insert(6, vec![0u8; 128]);

                let mut grp = HostCollectiveGroup::new(
                    CardRank(rank),
                    world,
                    DEFAULT_COLLECTIVE_TIMEOUT,
                    mem,
                    ar,
                )?
                .with_integrity_check(true);

                let base = HBM_BASE + HBM_GUARD_BYTES + 4096;
                // Run 2 coordinated steps (6 consecutive collectives exercising ping-pong wrap).
                for rep in 0..2u64 {
                    let decision = StepDecision {
                        step_seq: rep + 1,
                        rows: 4,
                        drafts_enabled: true,
                        draft_count: 3,
                        stop: false,
                        cancel: false,
                        ctx_bucket: 8192,
                        expected_exchanges: 3,
                    };
                    grp.barrier_ready(&decision)?;

                    let s0 = rep * 3 + 1;
                    let src = CardSpan::checked_hbm(base, 0, 0, shard_bytes)?;
                    let dst = CardSpan::checked_hbm(base + 4096, 1, 0, gathered_bytes)?;
                    grp.all_gather(src, dst, ExchangeTag::new(s0, 3))?;
                    for peer in 0..world {
                        let want: Vec<u8> = (0..shard_bytes as usize)
                            .map(|i| (((peer + 1) * 53 + i * 17) & 0xff) as u8)
                            .collect();
                        let got = &grp.io_mut().buffers[&1]
                            [peer * shard_bytes as usize..(peer + 1) * shard_bytes as usize];
                        if got != want.as_slice() {
                            return Err(format!("rank {rank} all_gather mismatch at peer {peer}"));
                        }
                    }

                    let bspan = CardSpan::checked_hbm(base + 16384, 2, 0, 512)?;
                    grp.broadcast(CardRank(2), bspan, ExchangeTag::new(s0 + 1, 4))?;
                    if grp.io_mut().buffers[&2] != vec![0xAB; 512] {
                        return Err(format!("rank {rank} broadcast mismatch"));
                    }

                    let r_src = CardSpan::checked_hbm(base + 20480, 3, 0, 256)?;
                    let r_dst = CardSpan::checked_hbm(base + 24576, 4, 0, 256)?;
                    grp.all_reduce_ordered_f32(r_src, r_dst, ExchangeTag::new(s0 + 2, 5))?;
                    for i in 0..64usize {
                        let want = (((1.0e7f32 + i as f32) + 0.125f32 * (i as f32 + 1.0))
                            + (-1.0e7f32))
                            + 0.25f32 * (i as f32 + 1.0);
                        let got = f32::from_le_bytes(
                            grp.io_mut().buffers[&4][i * 4..(i + 1) * 4]
                                .try_into()
                                .unwrap(),
                        );
                        if got.to_bits() != want.to_bits() {
                            return Err(format!(
                                "rank {rank} ordered_f32[{i}] bits {:#x} != {:#x}",
                                got.to_bits(),
                                want.to_bits()
                            ));
                        }
                    }
                }

                // Step 3: 1 BF16 canonical reduction.
                let step3 = StepDecision {
                    step_seq: 3,
                    rows: 1,
                    drafts_enabled: false,
                    draft_count: 0,
                    stop: false,
                    cancel: false,
                    ctx_bucket: 8192,
                    expected_exchanges: 1,
                };
                grp.barrier_ready(&step3)?;
                let b_src = CardSpan::checked_hbm(base + 28672, 5, 0, 128)?;
                let b_dst = CardSpan::checked_hbm(base + 32768, 6, 0, 128)?;
                grp.all_reduce_ordered_bf16(
                    b_src,
                    b_dst,
                    ExchangeTag::new(7, EXCHANGE_LAYER_NONE),
                )?;
                for i in 0..64usize {
                    let mut acc = 0.0f32;
                    for r in 0..world {
                        let x = crate::fp8::bf16_to_f32(crate::fp8::f32_to_bf16_rne(
                            (r as f32 + 1.0) * 0.5 + (i as f32) * 0.0625,
                        ));
                        acc = if r == 0 { x } else { acc + x };
                    }
                    let want = crate::fp8::f32_to_bf16_rne(acc);
                    let got = u16::from_le_bytes(
                        grp.io_mut().buffers[&6][i * 2..(i + 1) * 2].try_into().unwrap(),
                    );
                    if got != want {
                        return Err(format!("rank {rank} ordered_bf16[{i}] {got:#x} != {want:#x}"));
                    }
                }
                // Step 4: coordinated clean stop (0 exchanges).
                let stop_step = StepDecision {
                    step_seq: 4,
                    rows: 0,
                    drafts_enabled: false,
                    draft_count: 0,
                    stop: true,
                    cancel: false,
                    ctx_bucket: 8192,
                    expected_exchanges: 0,
                };
                grp.barrier_ready(&stop_step)?;
                grp.close()
            })
        })
        .collect();

    for h in handles {
        h.join().unwrap().unwrap();
    }
}

#[test]
fn host_collective_refuses_mismatched_step_decision_before_launch() {
    let world = 4usize;
    let arena = ShmCollectiveArena::new_heap(world, 512).unwrap();
    let handles: Vec<_> = (0..world)
        .map(|rank| {
            let ar = Arc::clone(&arena);
            std::thread::spawn(move || {
                let mut m = MockCardMemory::default();
                m.buffers.insert(0, vec![1u8; 64]);
                m.buffers.insert(1, vec![0u8; 256]);
                let mut g = HostCollectiveGroup::new(
                    CardRank(rank),
                    world,
                    DEFAULT_COLLECTIVE_TIMEOUT,
                    m,
                    ar,
                )
                .unwrap();
                // Card 2 receives a different draft_count decision than cards 0, 1, 3.
                let decision = StepDecision {
                    step_seq: 1,
                    rows: if rank == 2 { 1 } else { 4 },
                    drafts_enabled: rank != 2,
                    draft_count: if rank == 2 { 0 } else { 3 },
                    stop: false,
                    cancel: false,
                    ctx_bucket: 8192,
                    expected_exchanges: 2,
                };
                g.barrier_ready(&decision)
            })
        })
        .collect();

    let mut saw_mismatch = false;
    for h in handles {
        let err = h.join().unwrap().unwrap_err();
        assert!(
            err.contains("decision mismatch") || err.contains("aborted"),
            "expected pre-launch refusal, got: {err}"
        );
        if err.contains("decision mismatch") {
            saw_mismatch = true;
        }
    }
    assert!(saw_mismatch, "at least one rank must report the explicit decision mismatch");
    assert!(arena.is_aborted(), "arena must be aborted after decision mismatch");
}

#[test]
fn host_collective_timeout_names_card_count_and_layer_and_aborts_peers() {
    let arena = ShmCollectiveArena::new_heap(2, 512).unwrap();
    let mut m = MockCardMemory::default();
    m.buffers.insert(0, vec![7u8; 64]);
    m.buffers.insert(1, vec![0u8; 128]);
    let mut g = HostCollectiveGroup::new(
        CardRank(1),
        2,
        Duration::from_millis(60),
        m,
        Arc::clone(&arena),
    )
    .unwrap();
    let base = HBM_BASE + HBM_GUARD_BYTES + 4096;
    // Peer 0 never joins -> rank 1 times out cleanly naming card=1, seq=17, layer=42.
    let err = g
        .all_gather(
            CardSpan::checked_hbm(base, 0, 0, 64).unwrap(),
            CardSpan::checked_hbm(base + 4096, 1, 0, 128).unwrap(),
            ExchangeTag::new(17, 42),
        )
        .unwrap_err();
    assert!(err.contains("card 1"), "{err}");
    assert!(err.contains("seq=17"), "{err}");
    assert!(err.contains("layer=42"), "{err}");
    assert!(err.contains("timed out"), "{err}");
    assert!(arena.is_aborted(), "timeout must abort all peers cleanly");
}

#[test]
fn host_collective_aborts_cleanly_on_peer_failure() {
    let arena = ShmCollectiveArena::new_heap(2, 512).unwrap();
    let a0 = Arc::clone(&arena);
    let a1 = Arc::clone(&arena);
    let h0 = std::thread::spawn(move || {
        let mut m = MockCardMemory::default();
        m.buffers.insert(0, vec![1u8; 64]);
        m.buffers.insert(1, vec![0u8; 128]);
        let mut g = HostCollectiveGroup::new(
            CardRank(0),
            2,
            DEFAULT_COLLECTIVE_TIMEOUT,
            m,
            a0,
        )
        .unwrap();
        let base = HBM_BASE + HBM_GUARD_BYTES + 4096;
        g.all_gather(
            CardSpan::checked_hbm(base, 0, 0, 64).unwrap(),
            CardSpan::checked_hbm(base + 4096, 1, 0, 128).unwrap(),
            ExchangeTag::new(1, 9),
        )
    });
    std::thread::sleep(Duration::from_millis(15));
    a1.abort();
    let err = h0.join().unwrap().unwrap_err();
    assert!(err.contains("card 0") && err.contains("seq=1") && err.contains("layer=9") && err.contains("aborted"), "{err}");
}

#[test]
fn border_bank_tracker_enforces_ring_conservation_and_rejects_hazards() {
    let mut tr = BorderBankTracker::new();
    assert!(tr.is_drained());
    tr.assert_conserved().unwrap();

    // Full ping-pong overlap: Bank 0 computing RX while Bank 1 receives next seq;
    // Bank 0 sending TX while Bank 1 computes next TX.
    tr.begin_recv(BorderBank::ZERO, 10).unwrap();
    assert!(tr.begin_recv(BorderBank::ZERO, 11).is_err(), "double begin_recv on Bank 0 must fail");
    tr.finish_recv(BorderBank::ZERO, 10).unwrap();
    tr.begin_compute_rx(BorderBank::ZERO, 10).unwrap();
    tr.begin_recv(BorderBank::ONE, 11).unwrap();
    tr.assert_conserved().unwrap();
    assert_eq!(tr.inflight_rx(), 1);
    assert_eq!(tr.peak_inflight_rx(), 1);

    tr.begin_compute_tx(BorderBank::ZERO, 10).unwrap();
    tr.finish_compute_tx(BorderBank::ZERO, 10).unwrap();
    tr.begin_send(BorderBank::ZERO, 10).unwrap();
    // Bank 0 still Sending -> compute may NOT overwrite Bank 0, MUST use Bank 1!
    assert!(
        tr.begin_compute_tx(BorderBank::ZERO, 11).is_err(),
        "TX bank hazard: writing Bank 0 while Sending must fail closed"
    );
    tr.begin_compute_tx(BorderBank::ONE, 11).unwrap();
    tr.assert_conserved().unwrap();

    // Complete Bank 0 RX compute + Bank 0 TX send, then Bank 1 RX + Bank 1 TX.
    tr.finish_compute_rx(BorderBank::ZERO, 10).unwrap();
    tr.finish_send(BorderBank::ZERO, 10).unwrap();
    assert!(tr.finish_recv(BorderBank::ONE, 999).is_err(), "mismatched seq must fail");
    tr.finish_recv(BorderBank::ONE, 11).unwrap();
    tr.begin_compute_rx(BorderBank::ONE, 11).unwrap();
    tr.finish_compute_rx(BorderBank::ONE, 11).unwrap();
    tr.finish_compute_tx(BorderBank::ONE, 11).unwrap();
    tr.begin_send(BorderBank::ONE, 11).unwrap();
    tr.finish_send(BorderBank::ONE, 11).unwrap();

    assert!(tr.is_drained());
    tr.assert_conserved().unwrap();
    assert_eq!(tr.rx_bank_hits(), [1, 1]);
    assert_eq!(tr.tx_bank_hits(), [1, 1]);
}

#[test]
fn hls2_scale_up_ports_partitions_all_21_ports_per_module_with_symmetry_and_crossings() {
    use std::collections::BTreeSet;

    // Invalid self-links and out-of-range module IDs fail closed.
    for m in 0..HLS2_MAX_MODULES {
        assert!(hls2_scale_up_ports(m, m).is_err());
    }
    assert!(hls2_scale_up_ports(0, 8).is_err());
    assert!(hls2_scale_up_ports(8, 0).is_err());

    // Verify exact crossed pairs `(0, 2)` and `(4, 6)` from Tier B connectivity_autogen_HLS2.cpp.
    assert_eq!(hls2_scale_up_ports(0, 2).unwrap(), ([10, 11, 12], [16, 17, 18]));
    assert_eq!(hls2_scale_up_ports(2, 0).unwrap(), ([16, 17, 18], [10, 11, 12]));
    assert_eq!(hls2_scale_up_ports(4, 6).unwrap(), ([16, 17, 18], [10, 11, 12]));
    assert_eq!(hls2_scale_up_ports(6, 4).unwrap(), ([10, 11, 12], [16, 17, 18]));

    let want_all_scale_up: BTreeSet<u8> = (0u8..24)
        .filter(|p| !HLS2_SCALE_OUT_PORTS.contains(p))
        .collect();
    assert_eq!(want_all_scale_up.len(), 21);

    for src in 0..HLS2_MAX_MODULES {
        let mut seen = BTreeSet::new();
        for dst in 0..HLS2_MAX_MODULES {
            if src == dst {
                continue;
            }
            let (sp, dp) = hls2_scale_up_ports(src, dst).unwrap();
            let (rev_sp, rev_dp) = hls2_scale_up_ports(dst, src).unwrap();
            assert_eq!((rev_sp, rev_dp), (dp, sp), "asymmetric wiring for {src}<->{dst}");
            for p in sp {
                assert!(!HLS2_SCALE_OUT_PORTS.contains(&p), "forbidden scale-out port {p}");
                assert!(seen.insert(p), "module {src} reused port {p} on peer {dst}");
            }
        }
        assert_eq!(seen, want_all_scale_up, "module {src} scale-up port set mismatch");
    }
}

#[test]
fn scale_up_roce_admission_and_firmware_auth_fail_closed() {
    let valid_auth = ScaleUpFirmwareAuth {
        magic: NIC_WTD_AUTH_MAGIC,
        abi_version: NIC_WTD_MIN_ABI_VERSION,
        capability_bits: NIC_WTD_REQUIRED_CAPS,
        readback_sha384: [0xA5; 48],
        readback_matched: true,
    };
    let mods = [Some(0), Some(2), Some(1), Some(3)];

    // 1. Network firmware off by default -> fail closed.
    assert!(
        validate_scale_up_roce_admission(
            TransportKind::NicRawDb,
            false,
            RoceDispatchPolicy::AutoByPayload,
            &mods,
            8,
            Some(&valid_auth),
        )
        .unwrap_err()
        .contains("off by default")
    );
    // 2. VendorNicFw refused (cannot coexist with Direct-SCAL).
    assert!(
        validate_scale_up_roce_admission(
            TransportKind::VendorNicFw,
            true,
            RoceDispatchPolicy::AutoByPayload,
            &mods,
            8,
            Some(&valid_auth),
        )
        .unwrap_err()
        .contains("libSynapse")
    );
    // 3. Missing uverbs -> fail closed (never silently downgrade).
    assert!(
        validate_scale_up_roce_admission(
            TransportKind::NicRawDb,
            true,
            RoceDispatchPolicy::Pinned(TransportKind::NicRawDb),
            &mods,
            0,
            None,
        )
        .unwrap_err()
        .contains("uverbs")
    );
    // 4. Stage-5 firmware auth failures (`AGENTS.md §6.3`): missing, bad magic, old ABI,
    //    missing caps, unverified readback, zero SHA-384.
    assert!(
        validate_scale_up_roce_admission(
            TransportKind::NicWtd,
            true,
            RoceDispatchPolicy::Pinned(TransportKind::NicWtd),
            &mods,
            8,
            None,
        )
        .unwrap_err()
        .contains("nic-up-wtd")
    );
    for bad in [
        ScaleUpFirmwareAuth { magic: 0xDEAD_BEEF, ..valid_auth.clone() },
        ScaleUpFirmwareAuth { abi_version: 0, ..valid_auth.clone() },
        ScaleUpFirmwareAuth { capability_bits: NIC_WTD_CAP_LINEAR_RDMA, ..valid_auth.clone() },
        ScaleUpFirmwareAuth { readback_matched: false, ..valid_auth.clone() },
        ScaleUpFirmwareAuth { readback_sha384: [0u8; 48], ..valid_auth.clone() },
    ] {
        assert!(bad.verify().is_err(), "bad firmware auth must fail closed: {bad:?}");
    }
    // 5. Missing or duplicate module_id -> fail closed.
    assert!(
        validate_scale_up_roce_admission(
            TransportKind::NicRawDb,
            true,
            RoceDispatchPolicy::Pinned(TransportKind::NicRawDb),
            &[Some(0), None, Some(2), Some(3)],
            8,
            None,
        )
        .unwrap_err()
        .contains("module_id")
    );
    assert!(
        validate_scale_up_roce_admission(
            TransportKind::NicRawDb,
            true,
            RoceDispatchPolicy::Pinned(TransportKind::NicRawDb),
            &[Some(0), Some(1), Some(1), Some(3)],
            8,
            None,
        )
        .unwrap_err()
        .contains("duplicate")
    );
    // 6. Valid AutoByPayload admission resolves exact crossed hop 0->2.
    let rep = validate_scale_up_roce_admission(
        TransportKind::NicWtd,
        true,
        RoceDispatchPolicy::AutoByPayload,
        &mods,
        8,
        Some(&valid_auth),
    )
    .unwrap();
    assert_eq!(rep.hop_ports[0], ([10, 11, 12], [16, 17, 18]));
    assert_eq!(rep.hop_ports[1], ([0, 1, 3], [0, 1, 3]));
    assert_eq!(rep.hop_ports[2], ([16, 17, 18], [16, 17, 18]));

    // 7. Multi-process live refusal on the linked SDK surfaces root prerequisite first and never downgrades.
    let r_off = live_scale_up_roce_refusal(TransportKind::NicRawDb, false, &mods, 8);
    assert!(r_off.contains("off by default"), "{r_off}");
    let r_uverbs = live_scale_up_roce_refusal(TransportKind::NicRawDb, true, &mods, 0);
    assert!(r_uverbs.contains("uverbs"), "{r_uverbs}");
    let r_sdk = live_scale_up_roce_refusal(TransportKind::NicRawDb, true, &mods, 8);
    assert!(
        r_sdk.contains(&LIVE_SDK_REV[..8])
            && r_sdk.contains("single-process ExchangeSession")
            && r_sdk.contains("never silently downgrading"),
        "{r_sdk}"
    );
}

#[test]
fn striped_wqes_enforce_checked_hbm_rattle_bounds_and_roundtrip_wire_words() {
    use g2cf_proto::network::wqe::{Rx as RxWqe, Tx as TxWqe};

    let ports = hls2_scale_up_ports(0, 2).unwrap();
    let loc_base = HBM_BASE + HBM_GUARD_BYTES + (16 << 20);
    let rem_base = HBM_BASE + HBM_GUARD_BYTES + (64 << 20);
    for &bytes in &[129u64, 33_792, (4 << 20) + 128, 17_301_504] {
        let loc = CardSpan::checked_hbm(loc_base, 1, 0, bytes).unwrap();
        let rem = CardSpan::checked_hbm(rem_base, 1, 4096, bytes).unwrap();
        let wqes = build_striped_wqes(ports, loc, rem, 7, 0x1234_5678).unwrap();
        assert_eq!(wqes.len(), HLS2_PORTS_PER_PAIR);
        let mut total = 0u64;
        for (i, w) in wqes.iter().enumerate() {
            assert_eq!(w.local_port, ports.0[i]);
            assert_eq!(w.remote_port, ports.1[i]);
            let tx = TxWqe::decode(w.tx_words).unwrap();
            let rx = RxWqe::decode(w.rx_words).unwrap();
            assert_eq!(u64::from(tx.bytes), w.local_span.bytes);
            assert_eq!(rx.bytes, tx.bytes);
            assert_eq!(tx.local, loc_base + total);
            assert_eq!(tx.remote, rem_base + total);
            assert_eq!(tx.tag, 0x1234_5678);
            assert_eq!(rx.tag, 0x1234_5678);
            total += w.local_span.bytes;
        }
        assert_eq!(total, bytes);
    }

    // Protected first 128 MiB HBM guard must be rejected even if passed as an unchecked CardSpan.
    let bad_loc = CardSpan { device_addr: HBM_BASE + 4096, buffer_id: 1, offset: 0, bytes: 4096 };
    let good_rem = CardSpan::checked_hbm(rem_base, 1, 0, 4096).unwrap();
    assert!(build_striped_wqes(ports, bad_loc, good_rem, 0, 1).is_err());
    assert!(build_striped_wqes(ports, good_rem, bad_loc, 0, 1).is_err());
}

#[test]
fn scale_up_roce_transport_selects_rawdb_and_wtd_and_overlaps_double_buffered_banks() {
    let valid_auth = ScaleUpFirmwareAuth {
        magic: NIC_WTD_AUTH_MAGIC,
        abi_version: NIC_WTD_MIN_ABI_VERSION,
        capability_bits: NIC_WTD_REQUIRED_CAPS,
        readback_sha384: [0x5A; 48],
        readback_matched: true,
    };
    let mods = [Some(0), Some(2), Some(1), Some(3)]; // exercises crossed 0<->2 hop!
    let report = validate_scale_up_roce_admission(
        TransportKind::NicWtd,
        true,
        RoceDispatchPolicy::AutoByPayload,
        &mods,
        8,
        Some(&valid_auth),
    )
    .unwrap();

    let tile_bytes: usize = (4 << 20) + 4096; // > 4 MiB -> NicWtd
    let step_bytes: usize = 33_792; // <= 4 MiB -> NicRawDb
    let bank_stride = (tile_bytes + 4096) as u64;
    let base_rx = HBM_BASE + HBM_GUARD_BYTES + (32 << 20);
    let base_tx = HBM_BASE + HBM_GUARD_BYTES + (64 << 20);
    let fabric = MockScaleUpFabric::new(Duration::from_micros(50));

    for rank in 0..4 {
        fabric.register_hbm(rank, 1, (bank_stride * 4) as usize); // RX banks 0/1 + step RX banks 0/1
        fabric.register_hbm(rank, 2, (bank_stride * 4) as usize); // TX banks 0/1 + step TX banks 0/1
        for bank in [BorderBank::ZERO, BorderBank::ONE] {
            let off_t = bank.index() as u64 * bank_stride;
            let off_s = (2 + bank.index() as u64) * bank_stride;
            fabric.register_rx_anchor(rank, bank, false, base_rx + off_t, 1, off_t);
            fabric.register_rx_anchor(rank, bank, true, base_rx + off_s, 1, off_s);
        }
    }

    let tile_payloads: Vec<Vec<u8>> = (0..4usize)
        .map(|k| (0..tile_bytes).map(|i| ((i.wrapping_mul(31) ^ (k * 97 + 13)) & 0xff) as u8).collect())
        .collect();
    let step_payloads: Vec<Vec<u8>> = (0..4usize)
        .map(|k| (0..step_bytes).map(|i| ((i.wrapping_mul(17) ^ (k * 53 + 7)) & 0xff) as u8).collect())
        .collect();

    let stats_per_rank: Vec<RoceWayStats> = std::thread::scope(|sc| {
        let mut joins = Vec::new();
        for rank in 0..4 {
            let rep = report.clone();
            let fab = fabric.clone();
            let tps = tile_payloads.clone();
            let sps = step_payloads.clone();
            joins.push(sc.spawn(move || {
                let mut tr = ScaleUpRoceTransport::new(
                    CardRank(rank),
                    &rep,
                    true,
                    true,
                    Duration::from_secs(5),
                    fab.endpoint(rank),
                )
                .unwrap();
                assert!(tr.supports_async_borders());
                assert_eq!(tr.select_send_way(step_bytes as u64).unwrap(), TransportKind::NicRawDb);
                assert_eq!(tr.select_send_way(tile_bytes as u64).unwrap(), TransportKind::NicWtd);

                // Pipeline 4 >4 MiB tiles (NicWtd) across banks 0 and 1, keeping previous TX in flight!
                let mut pending_tx: Option<AsyncTransferToken> = None;
                for k in 0..4usize {
                    let bank = BorderBank::from_seq(k as u64);
                    let off = bank.index() as u64 * bank_stride;
                    let rx_span = CardSpan::checked_hbm(base_rx + off, 1, off, tile_bytes as u64).unwrap();
                    let tx_span = CardSpan::checked_hbm(base_tx + off, 2, off, tile_bytes as u64).unwrap();
                    if rank > 0 {
                        let tag = TransferTag {
                            step_seq: 100 + k as u64,
                            lane_mask: 1,
                            stage_hop: (rank - 1) as u16,
                            kind: TransferKind::ForwardTile,
                        };
                        let tok = tr.begin_recv(CardRank(rank - 1), rx_span, tag, bank).unwrap();
                        assert_eq!(tok.way, TransportKind::NicWtd);
                        tr.finish_recv(tok).unwrap();
                        let got = fab.read_hbm(rank, 1, off as usize, tile_bytes);
                        assert_eq!(got, tps[k], "rank {rank} tile {k} payload corrupted");
                        fab.write_hbm(rank, 2, off as usize, &got);
                    } else {
                        fab.write_hbm(rank, 2, off as usize, &tps[k]);
                    }
                    if rank < 3 {
                        let tag = TransferTag {
                            step_seq: 100 + k as u64,
                            lane_mask: 1,
                            stage_hop: rank as u16,
                            kind: TransferKind::ForwardTile,
                        };
                        let tok = tr.begin_send(CardRank(rank + 1), tx_span, tag, bank).unwrap();
                        assert_eq!(tok.way, TransportKind::NicWtd);
                        if let Some(prev) = pending_tx.replace(tok) {
                            tr.finish_send(prev).unwrap();
                        }
                    }
                }
                if let Some(prev) = pending_tx.take() {
                    tr.finish_send(prev).unwrap();
                }

                // Also send 4 <=4 MiB decode steps (NicRawDb) across banks 0 and 1!
                for k in 0..4usize {
                    let bank = BorderBank::from_seq(k as u64);
                    let off = (2 + bank.index() as u64) * bank_stride;
                    let rx_span = CardSpan::checked_hbm(base_rx + off, 1, off, step_bytes as u64).unwrap();
                    let tx_span = CardSpan::checked_hbm(base_tx + off, 2, off, step_bytes as u64).unwrap();
                    if rank > 0 {
                        let tag = TransferTag {
                            step_seq: 200 + k as u64,
                            lane_mask: 1,
                            stage_hop: (rank - 1) as u16,
                            kind: TransferKind::ForwardResidual,
                        };
                        let tok = tr.begin_recv(CardRank(rank - 1), rx_span, tag, bank).unwrap();
                        assert_eq!(tok.way, TransportKind::NicRawDb);
                        tr.finish_recv(tok).unwrap();
                        let got = fab.read_hbm(rank, 1, off as usize, step_bytes);
                        assert_eq!(got, sps[k], "rank {rank} step {k} payload corrupted");
                        fab.write_hbm(rank, 2, off as usize, &got);
                    } else {
                        fab.write_hbm(rank, 2, off as usize, &sps[k]);
                    }
                    if rank < 3 {
                        let tag = TransferTag {
                            step_seq: 200 + k as u64,
                            lane_mask: 1,
                            stage_hop: rank as u16,
                            kind: TransferKind::ForwardResidual,
                        };
                        let tok = tr.begin_send(CardRank(rank + 1), tx_span, tag, bank).unwrap();
                        assert_eq!(tok.way, TransportKind::NicRawDb);
                        tr.finish_send(tok).unwrap();
                    }
                }

                if rank < 3 {
                    assert_eq!(tr.tile_banks().tx_bank_hits(), [2, 2]);
                    assert_eq!(tr.step_banks().tx_bank_hits(), [2, 2]);
                }
                if rank > 0 {
                    assert_eq!(tr.tile_banks().rx_bank_hits(), [2, 2]);
                    assert_eq!(tr.step_banks().rx_bank_hits(), [2, 2]);
                }
                assert_eq!(tr.inflight_count(), 0);
                let st = tr.stats();
                tr.close().unwrap();
                st
            }));
        }
        joins.into_iter().map(|j| j.join().unwrap()).collect()
    });

    for (rank, st) in stats_per_rank.iter().enumerate() {
        if rank < 3 {
            assert_eq!(st.wtd_sends, 4);
            assert_eq!(st.rawdb_sends, 4);
            assert_eq!(st.wtd_bytes, 4 * tile_bytes as u64);
            assert_eq!(st.rawdb_bytes, 4 * step_bytes as u64);
        }
        if rank > 0 {
            assert_eq!(st.wtd_recvs, 4);
            assert_eq!(st.rawdb_recvs, 4);
        }
    }

    // Verify 1-bit wire corruption fails closed immediately under verify_integrity=true.
    fabric.inject_bit_flip_once(0, 999);
    let mut t0 = ScaleUpRoceTransport::new(
        CardRank(0),
        &report,
        true,
        true,
        Duration::from_secs(2),
        fabric.endpoint(0),
    )
    .unwrap();
    let mut t1 = ScaleUpRoceTransport::new(
        CardRank(1),
        &report,
        true,
        true,
        Duration::from_secs(2),
        fabric.endpoint(1),
    )
    .unwrap();
    let tag = TransferTag {
        step_seq: 999,
        lane_mask: 1,
        stage_hop: 0,
        kind: TransferKind::ForwardResidual,
    };
    let off = 2 * bank_stride;
    let tx_s = CardSpan::checked_hbm(base_tx + off, 2, off, step_bytes as u64).unwrap();
    let rx_s = CardSpan::checked_hbm(base_rx + off, 1, off, step_bytes as u64).unwrap();
    let tok0 = t0.begin_send(CardRank(1), tx_s, tag, BorderBank::ZERO).unwrap();
    t0.finish_send(tok0).unwrap();
    let tok1 = t1.begin_recv(CardRank(0), rx_s, tag, BorderBank::ZERO).unwrap();
    let err = t1.finish_recv(tok1).unwrap_err();
    assert!(err.contains("integrity checksum mismatch"), "{err}");
    t0.close().unwrap();
    t1.close().unwrap();
}

#[test]
fn host_memory_transport_async_double_buffered_overlaps_and_matches_sync_exact() {
    let slot_bytes = 65_536usize;
    let (tile_rings, tile_per) = super::super::worker::build_chain_rings(4, 2, slot_bytes).unwrap();
    let (_step_rings, step_per) = super::super::worker::build_chain_rings(4, 2, slot_bytes).unwrap();
    let _ = tile_rings;

    let payloads: Vec<Vec<u8>> = (0..6usize)
        .map(|k| (0..33_792usize).map(|i| ((i.wrapping_mul(29) ^ (k * 41 + 5)) & 0xff) as u8).collect())
        .collect();
    let base = HBM_BASE + HBM_GUARD_BYTES + 4096;

    std::thread::scope(|sc| {
        let mut joins = Vec::new();
        for (rank, ((ttx, trx), (stx, srx))) in tile_per.into_iter().zip(step_per).enumerate() {
            let ps = payloads.clone();
            joins.push(sc.spawn(move || {
                let mut mem = MockCardMemory::default();
                mem.buffers.insert(0, vec![0u8; slot_bytes * 2]);
                mem.buffers.insert(1, vec![0u8; slot_bytes * 2]);
                let mut tr = HostMemoryTransport::new(
                    CardRank(rank),
                    4,
                    Duration::from_secs(5),
                    mem,
                    ttx,
                    trx,
                )
                .with_step_rings(stx, srx)
                .with_integrity_check(true);
                assert!(tr.supports_async_borders());
                assert!(tr.supports_tile_rx_prefetch());

                let mut pending_tx: Option<AsyncTransferToken> = None;
                for (k, want) in ps.iter().enumerate() {
                    let bank = BorderBank::from_seq(k as u64);
                    let off = (bank.index() * slot_bytes) as u64;
                    let rx_s = CardSpan::checked_hbm(base + off, 0, off, want.len() as u64).unwrap();
                    let tx_s = CardSpan::checked_hbm(base + (64 << 20) + off, 1, off, want.len() as u64).unwrap();
                    if rank > 0 {
                        let tag = TransferTag {
                            step_seq: k as u64,
                            lane_mask: 1,
                            stage_hop: (rank - 1) as u16,
                            kind: TransferKind::ForwardTile,
                        };
                        let tok = tr.begin_recv(CardRank(rank - 1), rx_s, tag, bank).unwrap();
                        tr.finish_recv(tok).unwrap();
                        let got = tr.io_mut().buffers[&0][off as usize..off as usize + want.len()].to_vec();
                        assert_eq!(&got, want, "rank {rank} seq {k} mismatch");
                        tr.io_mut().buffers.get_mut(&1).unwrap()[off as usize..off as usize + want.len()]
                            .copy_from_slice(&got);
                    } else {
                        tr.io_mut().buffers.get_mut(&1).unwrap()[off as usize..off as usize + want.len()]
                            .copy_from_slice(want);
                    }
                    if rank < 3 {
                        let tag = TransferTag {
                            step_seq: k as u64,
                            lane_mask: 1,
                            stage_hop: rank as u16,
                            kind: TransferKind::ForwardTile,
                        };
                        let tok = tr.begin_send(CardRank(rank + 1), tx_s, tag, bank).unwrap();
                        if let Some(prev) = pending_tx.replace(tok) {
                            tr.finish_send(prev).unwrap();
                        }
                    }
                }
                if let Some(prev) = pending_tx.take() {
                    tr.finish_send(prev).unwrap();
                }
                if rank < 3 {
                    assert_eq!(tr.tile_banks().tx_bank_hits(), [3, 3]);
                }
                if rank > 0 {
                    assert_eq!(tr.tile_banks().rx_bank_hits(), [3, 3]);
                }
                assert_eq!(tr.inflight_count(), 0);
                tr.close().unwrap();
            }));
        }
        for j in joins {
            j.join().unwrap();
        }
    });
}

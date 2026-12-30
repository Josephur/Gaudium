//! Tests of the host client of the MME firmware against a link in host memory.

use super::*;

fn fake_link(mem: &mut Vec<u32>, arc: u32, idx: u32) -> MmeCoreLink {
    MmeCoreLink {
        base: mem.as_mut_ptr(),
        bytes: (mem.len() * 4) as u64,
        mapped: false,
        cfg_seq: 0,
        state: v::MmeCore::MmePassthrough,
        pending_active: false,
        was_active_before_pending: false,
        arc,
        engine_index: idx,
        caps: fw::CAP_REQUIRED | fw::CAP_ROUTER_SYNC,
        trouble: None,
    }
}

fn sample_routed_cfg() -> IndirectConfig {
    IndirectConfig {
        mode: fw::MODE_ROUTED,
        flags: fw::FLAG_ROUTER_SYNC_SOB,
        table_hbm_addr: 0x1001_6000_2000_0000,
        table_entries: 64,
        router_hbm_off: 64 * 32,
        router_entries: 128,
        wd_seq_start: 10,
        wd_seq_end: 0,
        sync_sob_lbu_addr: 0xF410_0100,
    }
}

fn bucket_cfg() -> IndirectConfig {
    IndirectConfig {
        mode: fw::MODE_BUCKET_V2,
        flags: fw::FLAG_WAIT_VIRT_TPC_SOB,
        router_hbm_off: 64 * 64,
        sync_sob_lbu_addr: 0,
        ..sample_routed_cfg()
    }
}

fn fake_core(mem: &mut Vec<u32>, arc: u32, index: u32, caps: u32) -> MmeCoreLink {
    let mut core = fake_link(mem, arc, index);
    core.caps = caps;
    core.set_ctl(ctrl::MAGIC, fw::MAGIC);
    core.set_ctl(ctrl::ABI_VERSION, fw::ABI_VERSION);
    core.set_ctl(ctrl::CAPS, caps);
    core.set_ctl(ctrl::STATE, fw::STATE_RUN);
    core.set_ctl(ctrl::ARC_NUM, arc);
    core.set_ctl(ctrl::ENGINE_INDEX, index);
    core
}

#[test]
fn v2_requires_disjoint_aligned_full_stride_windows() {
    let cfg = bucket_cfg();
    assert_eq!(cfg.validate(), Ok(()));
    let end = fw::HBM_WIN_SIZE as u32 - cfg.router_entries * 32;
    let mut last = cfg;
    last.router_hbm_off = end;
    assert!(last.validate().is_ok());
    let rejects = |edit: fn(&mut IndirectConfig)| {
        let mut bad = cfg;
        edit(&mut bad);
        assert!(bad.validate().is_err(), "accepted {bad:?}");
    };
    rejects(|c| c.table_hbm_addr += 32);
    rejects(|c| c.table_hbm_addr &= 0xffff_ffff);
    rejects(|c| c.router_hbm_off = 64 * 32);
    rejects(|c| c.router_hbm_off += 2);
    rejects(|c| c.router_hbm_off = fw::HBM_WIN_SIZE as u32 - 32);
    rejects(|c| c.router_entries = 0);
    rejects(|c| c.router_entries = 65_537);
    rejects(|c| c.table_entries = 65_537);
    rejects(|c| c.flags = 0x20);
    rejects(|c| c.sync_sob_lbu_addr = 0xf410_0100);
    rejects(|c| c.wd_seq_end = c.wd_seq_start);
    assert_eq!(fw::fault_name(9), "bad_bucket");
    assert_eq!(fw::fault_name(10), "bad_bias");
}

#[test]
fn boot_binds_both_cores_to_the_image_even_if_both_support_compact() {
    let mut a = vec![0; (fw::DCCM_BYTES / 4) as usize];
    let mut b = a.clone();
    for expected in [0xff, 0x1ff, 0x7ff] {
        for first in [0xff, 0x1ff, 0x3ff, 0x7ff, 0x1fff] {
            for second in [0xff, 0x1ff, 0x3ff, 0x7ff, 0x1fff] {
                let c0 = fake_core(&mut a, 31, 0, first);
                let c2 = fake_core(&mut b, 32, 1, second);
                let before = (a.clone(), b.clone());
                assert_eq!(
                    MmeCores::check_boot_pair(&c0, &c2, expected).is_ok(),
                    first == expected && second == expected
                );
                assert_eq!((&a, &b), (&before.0, &before.1));
            }
        }
    }
}

#[test]
fn compact_needs_both_capabilities_the_correct_pin_and_the_short_slot_stride() {
    let mut a = vec![0; (fw::DCCM_BYTES / 4) as usize];
    let mut b = a.clone();
    let c0 = fake_core(&mut a, 31, 0, 0x1ff);
    let old = fake_core(&mut b, 32, 1, 0xff);
    assert!(MmeCores::check_v2_pair(&c0, &old, true).is_err());
    assert!(MmeCores::check_v2_pair(&c0, &old, false).is_ok());
    let c2 = fake_core(&mut b, 32, 1, 0x1ff);
    assert!(MmeCores::check_v2_pair(&c0, &c2, true).is_ok());
    let mut cfg = bucket_cfg();
    cfg.router_hbm_off = fw::HBM_WIN_SIZE as u32 - 4 * cfg.router_entries;
    assert!(cfg.validate().is_err());
    cfg.flags |= CTRL_FLAG_COMPACT_BUCKETS;
    cfg.validate().unwrap();
    cfg.table_entries = 513;
    assert!(cfg.validate().is_err());
    cfg.table_entries = 64;
    let pair = MmeCores {
        dcore0: Mutex::new(c0),
        dcore2: Mutex::new(c2),
        indirect_v2: true,
    };
    assert!(pair.configure_reset_per_launch(&cfg).is_err());
    assert_eq!(pair.dcore0.lock().unwrap().ctl(ctrl::CFG_SEQ), 0);
    assert_eq!(pair.dcore2.lock().unwrap().ctl(ctrl::CFG_SEQ), 0);
}

#[test]
fn v2_requires_the_pinned_image_and_two_live_cores_before_either_write() {
    let mut a = vec![0; (fw::DCCM_BYTES / 4) as usize];
    let mut b = a.clone();
    let mut c0 = fake_core(&mut a, 31, 0, 0xff);
    let c2 = fake_core(&mut b, 32, 1, 0xff);
    assert!(c0.verify(0, false).unwrap_err().contains("staged image"));
    assert!(c0.configure(&bucket_cfg(), Duration::ZERO).is_err());
    assert_eq!(MmeCores::check_v2_pair(&c0, &c2, false), Ok(()));
    let pair = MmeCores {
        dcore0: Mutex::new(c0),
        dcore2: Mutex::new(c2),
        indirect_v2: true,
    };
    assert!(pair.supports_indirect_v2());
    for (field, bad) in [
        (ctrl::MAGIC, 0),
        (ctrl::ABI_VERSION, 2),
        (ctrl::ARC_NUM, 31),
        (ctrl::ENGINE_INDEX, 0),
        (ctrl::STATE, fw::STATE_FAULT),
        (ctrl::FAULT_CODE, fw::FAULT_BAD_MODE),
        (ctrl::CAPS, 0x7f),
        (ctrl::CFG_SEQ, 1),
        (ctrl::ACK_SEQ, 1),
        (ctrl::ACK_STATUS, fw::FAULT_BAD_MODE),
    ] {
        let prev = pair.dcore2.lock().unwrap().ctl(field);
        pair.dcore2.lock().unwrap().set_ctl(field, bad);
        let before = (a.clone(), b.clone());
        assert!(pair.configure_reset_per_launch(&bucket_cfg()).is_err());
        assert!(pair.configure_relative(&bucket_cfg(), 1).is_err());
        assert_eq!((&a, &b), (&before.0, &before.1));
        pair.dcore2.lock().unwrap().set_ctl(field, prev);
    }
}

#[test]
fn legacy_pair_keeps_v1_wave_without_bucket_admission() {
    let mut a = vec![0; (fw::DCCM_BYTES / 4) as usize];
    let mut b = a.clone();
    let c0 = fake_core(&mut a, 31, 0, 0x7f);
    let c2 = fake_core(&mut b, 32, 1, 0x7f);
    assert!(MmeCores::check_v2_pair(&c0, &c2, false).is_err());
    let pair = MmeCores {
        dcore0: Mutex::new(c0),
        dcore2: Mutex::new(c2),
        indirect_v2: false,
    };
    assert!(!pair.supports_indirect_v2());
    assert!(pair.supports_wait_virt_tpc_sob());
    assert!(pair.configure_reset_per_launch(&bucket_cfg()).is_err());
    assert!(pair.configure_relative(&bucket_cfg(), 1).is_err());
    for core in [&pair.dcore0, &pair.dcore2] {
        let link = core.lock().unwrap();
        assert_eq!(link.ctl(ctrl::CFG_SEQ), 0);
        link.set_ctl(ctrl::ACK_SEQ, 1);
    }
    let routed = sample_routed_cfg();
    pair.configure_reset_per_launch(&routed).unwrap();
    for core in [&pair.dcore0, &pair.dcore2] {
        let link = core.lock().unwrap();
        assert_eq!(link.ctl(ctrl::MODE), fw::MODE_ROUTED);
        assert_eq!(
            link.ctl(ctrl::FLAGS),
            routed.flags | fw::FLAG_RESET_ON_DISPATCH_ECB
        );
        link.set_ctl(ctrl::ACK_SEQ, 2);
    }
    assert_eq!(pair.configure_relative(&routed, 3), Ok((0, 0)));
}

#[test]
fn dccm_block_addresses_match_gaudi2_register_map() {
    assert_eq!(fw::dccm_block(31), Some(0x1000_007F_FC0C_0000));
    assert_eq!(fw::dccm_block(32), Some(0x1000_007F_FC4C_0000));
    assert_eq!(fw::dccm_block(30), None);
    assert_eq!(fw::dccm_block(33), None);
}

#[test]
fn indirect_config_validation_enforces_all_abi_constraints() {
    let good = sample_routed_cfg();
    assert_eq!(good.validate(), Ok(()));

    let mut bad_flags = good;
    bad_flags.flags |= 1 << 31;
    assert!(bad_flags.validate().unwrap_err().contains("unknown"));

    let mut bad_prefix = good;
    bad_prefix.table_hbm_addr = 0x0000_0000_2000_0000;
    assert!(bad_prefix.validate().unwrap_err().contains("prefix"));

    let mut bad_overlap = good;
    bad_overlap.router_hbm_off = 64;
    assert!(bad_overlap.validate().unwrap_err().contains("overlaps"));

    let mut bad_wd = good;
    bad_wd.wd_seq_start = 10;
    bad_wd.wd_seq_end = 10;
    assert!(bad_wd.validate().unwrap_err().contains("activation range"));

    let mut bad_sob = good;
    bad_sob.sync_sob_lbu_addr = 0xF410_0102;
    assert!(bad_sob.validate().unwrap_err().contains("SOB"));

    let mut stray_sob = good;
    stray_sob.flags = 0;
    stray_sob.sync_sob_lbu_addr = 0xF410_0100;
    assert!(stray_sob.validate().unwrap_err().contains("must be 0"));

    let mut bad_idx_rtr = good;
    bad_idx_rtr.mode = fw::MODE_INDEXED;
    bad_idx_rtr.flags = 0;
    bad_idx_rtr.sync_sob_lbu_addr = 0;
    assert!(bad_idx_rtr.validate().unwrap_err().contains("MODE_INDEXED"));
}

#[test]
fn late_ack_for_active_config_does_not_mark_core_quiet() {
    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 31, 0);
    let mut cfg = sample_routed_cfg();
    cfg.flags = 0;
    cfg.sync_sob_lbu_addr = 0;
    // Activation times out -> MmeLost.
    let err = link.configure(&cfg, Duration::from_millis(5)).unwrap_err();
    assert!(err.contains("no ack"), "{err}");
    assert!(!link.usable() && !link.quiet());

    // Late SUCCESS ACK for the active config proves firmware installed the table -> NOT quiet!
    let seq = link.cfg_seq;
    link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_NONE);
    link.set_ctl(ctrl::ACK_SEQ, seq);
    assert!(!link.stop(Duration::from_millis(5)));
    assert!(!link.quiet());

    // Only a refusal (from prior passthrough) or a firmware fault confirms quiescence.
    link.set_ctl(ctrl::STATE, fw::STATE_FAULT);
    assert!(link.stop(Duration::from_millis(5)));
    assert!(link.quiet() && !link.usable());
}

#[test]
fn late_ack_for_passthrough_restore_settles_quiet_and_stop_closes_admission() {
    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 31, 0);
    let err = link.set_passthrough(Duration::from_millis(5)).unwrap_err();
    assert!(err.contains("no ack"), "{err}");
    assert!(!link.usable() && !link.quiet());

    let seq = link.cfg_seq;
    link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_NONE);
    link.set_ctl(ctrl::ACK_SEQ, seq);
    assert!(link.stop(Duration::from_millis(5)));
    assert!(link.quiet() && !link.usable());
}

#[test]
fn refused_restore_from_active_mode_never_marks_core_quiet() {
    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 31, 0);
    link.state = v::MmeCore::MmeActive;
    // Restore to passthrough times out -> MmeLost with was_active_before_pending == true.
    let err = link.set_passthrough(Duration::from_millis(5)).unwrap_err();
    assert!(err.contains("no ack"), "{err}");
    assert!(!link.quiet());

    // Late REFUSAL for the passthrough restore leaves the core active -> must NOT mark quiet!
    let seq = link.cfg_seq;
    link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_BAD_MODE);
    link.set_ctl(ctrl::ACK_SEQ, seq);
    assert!(!link.stop(Duration::from_millis(5)));
    assert!(!link.quiet() && !link.usable());
}

#[test]
fn immediate_refusal_from_active_mode_never_marks_core_quiet() {
    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 31, 0);
    link.state = v::MmeCore::MmeActive;
    // Pre-populate immediate refusal for next cfg_seq (1) before calling set_passthrough():
    link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_BAD_MODE);
    link.set_ctl(ctrl::ACK_SEQ, 1);
    let err = link.set_passthrough(Duration::from_millis(20)).unwrap_err();
    assert!(err.contains("refused"), "{err}");
    assert!(!link.quiet() && !link.usable());
    assert!(!link.stop(Duration::from_millis(5)));
    assert!(!link.quiet());
}

#[test]
fn immediate_refusal_from_passthrough_marks_core_failed_and_quiet() {
    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 31, 0);
    let mut cfg = sample_routed_cfg();
    cfg.flags = 0;
    cfg.sync_sob_lbu_addr = 0;
    // Pre-populate immediate refusal for next cfg_seq (1) while in MmePassthrough:
    link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_BAD_MODE);
    link.set_ctl(ctrl::ACK_SEQ, 1);
    let err = link.configure(&cfg, Duration::from_millis(20)).unwrap_err();
    assert!(err.contains("refused"), "{err}");
    assert!(link.quiet() && !link.usable());
}

#[test]
fn stop_on_passthrough_link_permanently_closes_command_admission() {
    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 31, 0);
    // Simulate instant firmware ACK for passthrough inside stop():
    link.set_ctl(ctrl::ACK_SEQ, 1);
    link.set_ctl(ctrl::ACK_STATUS, fw::FAULT_NONE);
    assert!(link.stop(Duration::from_millis(5)));
    assert!(link.quiet());
    assert!(!link.usable(), "stop() must close command admission");
}

#[test]
fn router_sync_flag_requires_negotiated_capability() {
    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 31, 0);
    link.caps = fw::CAP_REQUIRED; // omits CAP_ROUTER_SYNC
    let err = link
        .configure(&sample_routed_cfg(), Duration::from_millis(5))
        .unwrap_err();
    assert!(err.contains("CAP_ROUTER_SYNC"), "{err}");
}

#[test]
fn wait_virt_tpc_sob_requires_routed_mode_and_capability() {
    let mut cfg = sample_routed_cfg();
    cfg.flags = fw::FLAG_WAIT_VIRT_TPC_SOB;
    cfg.sync_sob_lbu_addr = 0;
    assert!(cfg.validate().is_ok());

    let mut indexed = cfg;
    indexed.mode = fw::MODE_INDEXED;
    indexed.router_hbm_off = 0;
    indexed.router_entries = 0;
    assert!(indexed.validate().unwrap_err().contains("MODE_ROUTED"));

    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 31, 0);
    link.caps = fw::CAP_REQUIRED | fw::CAP_ROUTER_SYNC; // omits CAP_WAIT_VIRT_TPC_SOB
    let err = link.configure(&cfg, Duration::from_millis(5)).unwrap_err();
    assert!(err.contains("CAP_WAIT_VIRT_TPC_SOB"), "{err}");
}

#[test]
fn fault_during_wait_marks_core_failed_and_quiet() {
    let mut mem = vec![0u32; (fw::DCCM_BYTES / 4) as usize];
    let mut link = fake_link(&mut mem, 32, 1);
    link.set_ctl(ctrl::STATE, fw::STATE_FAULT);
    link.set_ctl(ctrl::FAULT_CODE, fw::FAULT_EXCEPTION);
    link.set_ctl(ctrl::F_ECR, 0x20000);
    let err = link.set_passthrough(Duration::from_millis(20)).unwrap_err();
    assert!(err.contains("faulted") && err.contains("0x20000"), "{err}");
    assert!(!link.usable() && link.quiet());
}

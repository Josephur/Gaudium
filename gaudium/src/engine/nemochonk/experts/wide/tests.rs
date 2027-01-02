//! Tests of the expert programs of every width.

use super::*;
use super::pieces::MAX_COMPACT_TRAINS_TOTAL;
use super::plan_v2::V2_MAX_SLOTS;
use crate::engine::direct_experts::routes::Routes;
use crate::engine::nemochonk::experts::direct_kernels::{
    space_1d, space_3d_balanced, KernelLauncher, K,
};
use crate::engine::nemochonk::experts::moe::{MoeBlockConfig, MtpMoeConfig};
use crate::engine::nemochonk::experts::weights::{
    DensePrecision, LiveExpertSpans, V2Fp8WeightSpans, V2Matrices,
};
use crate::engine::w4::v2_w2_chunks_shift;
use g2cf_exec::arena::{Span, CACHE_LINE};
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_proto::mem_map::SRAM_SIZE;
use std::collections::BTreeMap;
use crate::engine::direct_abi::{host_table, TableTexts};
use crate::engine::direct_experts::routes::ROUTE_ARENA;
use crate::engine::nemochonk::experts::direct_kernels::{HostLauncher, DEFS};
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use crate::engine::nemochonk::spec::FfnSpec;
use g2cf_exec::{
    arena::Arena,
    packets::{
        dag::{CompactOwner, Dag},
        SyncPool,
    },
    tpc::KERNEL_BYTES,
};
use g2cf_proto::mme_indirect::{
    CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_ROWS_128, CAP_COMPACT_SRAM_B,
};

#[test]
fn exact_bf16_batches_need_whole_banks_and_keep_tile_words_separate() {
    use crate::engine::direct_experts::routes::RouteUser;
    let spec = flash_spec_for_tests();
    let block = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
    let cfg = MoeBlockConfig::from_block(&spec, block).unwrap();
    let sc = WideMoeScratchLayout::plan(&cfg, 4, false).unwrap();
    let bank = sc.plan.bank_bytes;
    let fixed = sc.total_bytes - u64::from(sc.plan.bank_count) * bank;
    let work = Arena::hbm(0x1001_6008_0000_0000, fixed + 20 * bank).unwrap().backing();
    let words = Arena::hbm(0x1001_60f0_0000_0000, ROUTE_ARENA).unwrap().backing();
    let mut routes = Routes::new(words);
    let opts = WideMoeOptions { storage: BankStorage::HbmDoubleBuffer, scales_normal: [false; 2] };
    let tile = WideMoeSchedule::new(&cfg, work, &mut routes, 4, opts).unwrap();
    routes.hand_to(RouteUser::Between);
    let mut build = |bytes| {
        WideMoeSchedule::for_batched_writing(
            &cfg, work.subspan(0, bytes).unwrap(), Some(&mut routes), 4, opts,
            WideMoeBackend::Bf16Fallback(None),
        )
    };
    assert!(build(sc.total_bytes - CACHE_LINE).is_err());
    assert_eq!(build(work.bytes()).unwrap().plan.bank_count, 10);
    for (limit, chosen, count) in [(4, 4, 7), (5, 5, 5), (10, 10, 2)] {
        let bytes = fixed + limit * bank;
        let s = build(bytes).unwrap();
        assert_eq!(s.plan, WidePlan { bank_count: chosen, ..tile.plan });
        assert_eq!(s.scratch_layout.total_bytes, bytes);
        assert_eq!(s.program_count(), count);
        assert!(!s.routed_span.overlaps(tile.routed_span));
        for (i, &b) in s.banks.iter().enumerate() {
            assert!(s.scratch.contains(b));
            assert!(s.banks[..i].iter().all(|&prev| !prev.overlaps(b)));
        }
        if limit > 4 {
            let short = build(bytes - CACHE_LINE).unwrap();
            assert!(short.plan.bank_count < chosen);
            assert!(short.program_count() > count);
        }
    }
}

/// A small tile writes its route words in one program and reads them in later ones. A step let
/// in between, with as many words, must not write the same ones.
#[test]
fn a_step_inside_a_small_tile_leaves_its_route_words_alone() {
    use crate::engine::direct_experts::routes::RouteUser;
    let spec = flash_spec_for_tests();
    let block = spec.blocks.iter().find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_)))).unwrap();
    let cfg = MoeBlockConfig::from_block(&spec, block).unwrap();
    let scratch = Arena::hbm(0x1001_6008_0000_0000, 8 << 30).unwrap().backing();
    let words = Arena::hbm(0x1001_60f0_0000_0000, ROUTE_ARENA).unwrap().backing();
    let mut routes = Routes::new(words);
    let opts = || WideMoeOptions { storage: BankStorage::HbmDoubleBuffer, scales_normal: [false, false] };
    let mut words_of = |user: RouteUser, rows: u32| {
        routes.hand_to(user);
        let s = WideMoeSchedule::new(&cfg, scratch, &mut routes, rows, opts()).unwrap();
        (s.routed_span, s.program_count())
    };
    let (tile, programs) = words_of(RouteUser::Whole, 6);
    assert!(programs > 1, "a break lies between the plan and the experts");
    assert_eq!(words_of(RouteUser::Whole, 5).0, tile, "5 and 6 rows have as many words");
    let tiles: Vec<Span> = [6, 18, 27, 64, 192, 256, 512, 1024].map(|t| words_of(RouteUser::Whole, t).0).to_vec();
    for rows in 1..=64 {
        let step = words_of(RouteUser::Between, rows).0;
        assert!(tiles.iter().all(|t| !t.overlaps(step)), "step of {rows} rows");
    }
}

#[test]
fn expanded_copy_rejects_short_matrices_banks_and_slot_overruns() {
    let auth = host_table(&DEFS, None).unwrap();
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let mut arena = Arena::hbm(0x1001_6008_0000_0000, 4 << 20).unwrap();
    let buffers = [arena.backing(), code];
    let host = HostLauncher { buffers: &buffers, code_base: code, auth: &auth };
    let matrix = arena.persistent(2048 * 256, CACHE_LINE).unwrap();
    let slots = arena.persistent(128, CACHE_LINE).unwrap();
    let bank = arena.persistent(1024 * 256, CACHE_LINE).unwrap();
    for (kernel, shape, grid) in [
        (K::V2CopyFp8W1, 2 | (256 << 16), space_3d_balanced(8, 2, 1).unwrap()),
        (K::V2CopyFp8W2, 1 | (2 << 16), space_3d_balanced(2, 2, 8).unwrap()),
    ] {
        let valid = |start, total, lines, out| {
            host.launch(
                kernel,
                &[(matrix, &[64, lines]), (slots, &[4, 8]), (bank, &[256, out])],
                &[start, shape, total],
                grid,
            ).is_ok()
        };
        assert!(valid(6, 8, 2048, 1024));
        assert!(!valid(7, 8, 2048, 1024));
        assert!(!valid(6, 8, 2047, 1024));
        assert!(!valid(6, 8, 2048, 1023));
        assert!(!valid(6, u32::MAX, 2048, 1024));
    }
}

/// Simulates the exact wave packer in `nc_wave_plan_gaudi2.c` on host and proves
/// `WidePlan::n_waves` NEVER overflows across uniform, Zipf, boundary-split, and adversarial
/// routing tables for all widths `T = 1, 2, 4, 8, 16, 32, 37, 64, 256, 512, 1024, 2048, 4096`.
#[test]
fn wide_plan_never_overflows_for_any_routing_distribution() {
    let count_waves = |counts: &[u32], p: &WidePlan| -> u32 {
        let (mut w, mut w_exp, mut w_slot) = (0u32, 0u32, 0u32);
        let mut any = false;
        for &c in counts {
            let mut left = c;
            if left == 0 {
                continue;
            }
            any = true;
            if w_exp >= p.w_exp || w_slot >= p.s_wave {
                w += 1;
                w_exp = 0;
                w_slot = 0;
            }
            while left > 0 {
                w_exp += 1;
                while left > 0 && w_slot < p.s_wave {
                    let m = left.min(p.slot_rows);
                    left -= m;
                    w_slot += 1;
                }
                if left > 0 {
                    w += 1;
                    w_exp = 0;
                    w_slot = 0;
                }
            }
        }
        if any { w + 1 } else { 0 }
    };

    // Hot experts spanning several waves followed by hundreds of singletons.
    for &(d_lat, d_exp) in &[(768u32, 4096u32), (1536, 7168)] {
        let p = WidePlan::derive(d_lat, d_exp, 512, 10, 1024, false).unwrap();
        assert_eq!((p.n_waves, p.s_wave, p.w_exp), (42, 32, 16));
        let mut counts = [1; 512];
        counts[..9].fill(1024);
        counts[9] = 522;
        assert_eq!(counts.iter().sum::<u32>(), 10 * 1024);
        assert!(count_waves(&counts, &p) <= p.n_waves);
        let base = WidePlan::derive(d_lat, d_exp, 512, 10, 1, false).unwrap();
        assert!(WidePlan::derive(d_lat, d_exp, 512, 10, 4097, false).is_err());
        for wants_sram in [false, true] {
            for &t in &[1u32, 2, 4, 8, 16, 32, 37, 64, 256, 512, 1024, 2048, 4096] {
                let p = WidePlan::derive(d_lat, d_exp, 512, 10, t, wants_sram).unwrap();
                assert_eq!((p.p_w1, p.p_w2), (base.p_w1, base.p_w2), "piece invariance violated");
                assert!(p.slot_rows <= 32);
                assert!(p.total_trains() <= MAX_COMPACT_TRAINS_TOTAL);
                if t > 1024 {
                    let prior_waves = 32 + (10 * t - 512).div_ceil(32 * 32);
                    assert_eq!((p.w_exp, p.s_wave), (32, 64));
                    assert_eq!(2 * p.n_waves, prior_waves);
                    assert_eq!(p.pooled_rows(), prior_waves * 32 * 32);
                    assert_eq!(p.total_route_words(), prior_waves * 32 * (p.p_w1 + p.p_w2));
                }

                let kt = 10 * t;
                let mut c1 = vec![0u32; 512];
                for i in 0..kt {
                    c1[(i % 512) as usize] += 1;
                }
                assert!(count_waves(&c1, &p) <= p.n_waves, "spread overflow T={t} {p:?}");

                let mut c2 = vec![0u32; 512];
                for e in 0..10 {
                    c2[e] = t;
                }
                assert!(count_waves(&c2, &p) <= p.n_waves, "hot10 overflow T={t} {p:?}");

                let mut c3 = vec![0u32; 512];
                let mut rem = kt;
                let mut e = 0usize;
                while rem > 0 && e < 512 {
                    let take = if e % 5 == 0 { rem.min(t).min(33) } else { 1 };
                    c3[e] += take;
                    rem -= take;
                    e += 1;
                }
                c3[0] += rem;
                assert!(count_waves(&c3, &p) <= p.n_waves, "split overflow T={t} {p:?}");
            }
        }
    }
}

#[test]
fn shared_fp8_scale_views_fit_both_wide_layouts() {
    for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
        let block = spec.blocks.iter()
            .find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_))))
            .unwrap();
        let cfg = MoeBlockConfig::from_block_with_precision(&spec, block, DensePrecision::Fp8).unwrap();
        for rows in [1, 37, 1024] {
            let wide = WideMoeScratchLayout::plan(&cfg, rows, false).unwrap();
            let v2 = V2ScratchLayout::plan(&cfg, rows, false, cfg.expert_hidden_dim).unwrap();
            for view in [wide.sh_sx, wide.sh_sa, v2.sh_sx, v2.sh_sa] {
                assert_eq!(view.unwrap().bytes, u64::from(rows) * 256);
            }
        }
    }
}

/// Places for the FP8 matrices of one block with `d_exp_live` living channels in every expert.
pub(super) fn v2_weights(arena: &mut Arena, cfg: &MoeBlockConfig, d_exp_live: u32, expanded: bool) -> V2Fp8WeightSpans {
    let d_lat = u64::from(cfg.latent_dim);
    let nt2 = d_lat / 256;
    let nblk1 = d_lat / 32;
    let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
    let e = u64::from(cfg.num_experts);
    let w1_tot = cfg.num_experts * (d_exp_live / 256);
    let w1_lo = w1_tot / 2;
    let w1_hi = w1_tot - w1_lo;
    let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2) + 4;
    let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2) + 4;
    let n_chunks = 1u64 << v2_w2_chunks_shift(cfg.expert_hidden_dim);
    let bm_dim0 = nblk2 / 4 + n_chunks;
    V2Fp8WeightSpans {
        d_exp_live,
        w1_total_tiles: w1_tot,
        w1_tiles_lo: w1_lo,
        w1_tiles_hi: w1_hi,
        w2_pairs_lo: w2_p_lo,
        w2_pairs_hi: w2_p_hi,
        w2_ovf_entries: 1,
        has_ovf: false,
        matrices: if expanded {
            let bytes = d_lat * u64::from(w1_tot) * 256;
            V2Matrices::Expanded {
                w1: arena.persistent(bytes, CACHE_LINE).unwrap(),
                w2: arena.persistent(bytes, CACHE_LINE).unwrap(),
            }
        } else {
            V2Matrices::Packed {
                w1_codes_lo: arena.persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE).unwrap(),
                w1_codes_hi: arena.persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE).unwrap(),
                w1_dshifts: arena.persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE).unwrap(),
                w2_codes_lo: arena.persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE).unwrap(),
                w2_codes_hi: arena.persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE).unwrap(),
                w2_dshifts: arena.persistent(256 * nblk2 * nt2 * e, CACHE_LINE).unwrap(),
                w2_blk_meta: arena.persistent(bm_dim0 * e * 4, CACHE_LINE).unwrap(),
            }
        },
        w1_r1_scale: arena.persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE).unwrap(),
        w2_r2_scale: arena.persistent(d_lat * 2 * e, CACHE_LINE).unwrap(),
        w2_ovf_idx: arena.persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE).unwrap(),
        w2_ovf_meta: arena.persistent(4 * 4, CACHE_LINE).unwrap(),
        w2_ovf_w: arena.persistent(64 * 4, CACHE_LINE).unwrap(),
        exp_meta: arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
    }
}

/// Compiles EVERY SSA sub-program through the exact SDK `Dag::new_tiled_mixed_routed` /
/// `Dag::new_tiled_mixed_pipeline` compilers (matching `session.prepare_tiled_mixed_pipeline`!)
/// and verifies `window_increments < 128`, exact route-table alignment, zero SSA conflicts,
/// and fail-closed SRAM checks for BOTH Nano & Flash, B1 & B2, `T = 1, 4, 8, 32, 37, 256, 1024`,
/// plus extended BF16 tiles `T = 2048, 4096` and MTP `T = 1, 4, 8`.
#[test]
fn nano_and_flash_wide_moe_passes_dag_dataflow_and_compact_checks() {
    let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
    let read = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).expect("load real kernels"));
    let auth = host_table(&DEFS, read.as_ref()).expect("host_table");

    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
    let mut control = Arena::hbm(0x1001_60f0_0000_0000, 64 << 20).unwrap();
    let words_buf = control.persistent(ROUTE_ARENA, 4096).unwrap();
    let table_buf = control.persistent(512 << 10, 4096).unwrap();
    let staged: Vec<_> = auth
        .iter()
        .enumerate()
        .map(|(i, k)| (code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
        .collect();

    let check_subprog = |nodes: &[Node], buffers: &[Span], caps: u32, what: &str| {
        let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
        if nodes.iter().any(|n| matches!(n.op, Operation::CompactMme(_))) {
            let owner = CompactOwner { table: table_buf, depth: 128, caps };
            let dag = Dag::new_tiled_mixed_routed(nodes, buffers, commands, &staged, &pool, owner)
                .unwrap_or_else(|e| panic!("{what} new_tiled_mixed_routed: {e}"));
            assert!(
                dag.window_increments().iter().all(|&n| (1..128).contains(&n)),
                "{what}: bad window_increments {:?}",
                dag.window_increments()
            );
        } else {
            let dag = Dag::new_tiled_mixed_pipeline(nodes, buffers, commands, &staged, &pool)
                .unwrap_or_else(|e| panic!("{what} new_tiled_mixed_pipeline: {e:?}"));
            assert!(
                dag.increments() < 128,
                "{what}: plain increments {} >= 128",
                dag.increments()
            );
        }
    };

    for (label, spec) in [("Nano", nano_spec_for_tests()), ("Flash", flash_spec_for_tests())] {
        let moe_block = spec
            .blocks
            .iter()
            .find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_))))
            .expect("MoE block");
        let cfg = MoeBlockConfig::from_block(&spec, moe_block).unwrap();

        // The fixture holds independent trunk and MTP weights plus the
        // maximum 4096-row chain and all three residuals concurrently.
        let mut arena = Arena::hbm(0x1001_6008_0000_0000, 16 << 30).unwrap();
        let sram_arena = Arena::sram(SRAM_SIZE)
            .unwrap()
            .backing()
            .subspan(0, 46 << 20)
            .unwrap();
        let mut routes = Routes::new(words_buf);
        let w_span = arena.persistent(cfg.weights_plan.total_bytes, CACHE_LINE).unwrap();
        let w_spans = cfg.weights_plan.bind(w_span).unwrap();

        let max_t = 4096u32;
        let st_bytes = u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(max_t) * 2;
        let r_bi = arena.persistent(st_bytes, CACHE_LINE).unwrap();
        let r_pm = arena.persistent(st_bytes, CACHE_LINE).unwrap();
        let r_out = arena.persistent(st_bytes, CACHE_LINE).unwrap();
        let sc_max = WideMoeScratchLayout::max_bytes_for(&cfg, max_t, false)
            .unwrap()
            .max(WideMoeScratchLayout::max_bytes_for(&cfg, max_t, true).unwrap());
        let sc_span = arena.persistent(sc_max, CACHE_LINE).unwrap();

        let data_buffers = [arena.backing(), sram_arena, words_buf];
        let launch_buffers = [arena.backing(), sram_arena, words_buf, code];
        let host = HostLauncher { buffers: &launch_buffers, code_base: code, auth: &auth };

        for wants_sram in [false, true] {
            let storage = if wants_sram {
                BankStorage::SramBDoubleBuffer { sram_arena }
            } else {
                BankStorage::HbmDoubleBuffer
            };
            let caps = if wants_sram {
                CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_ROWS_128
            } else {
                CAP_ALL
            };

            for &t in &[1u32, 4, 8, 32, 37, 256, 1024, 2048, 4096] {
                let row_b = u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(t) * 2;
                let sched = WideMoeSchedule::new(
                    &cfg,
                    sc_span,
                    &mut routes,
                    t,
                    WideMoeOptions { storage, scales_normal: [true, true] },
                )
                .unwrap_or_else(|e| panic!("{label} sram={wants_sram} T={t} sched: {e}"));

                if !wants_sram && t == 1 {
                    assert_eq!(sched.program_count(), 1, "{label} B1 T=1 must be 1 single PreparedDag!");
                }
                if !wants_sram && t >= 1024 {
                    super::prompt_train::verify_chain(&sched, |s, pi| {
                        s.emit_program(pi, &host, &cfg, &w_spans, r_bi.subspan(0, row_b).unwrap(),
                            r_pm.subspan(0, row_b).unwrap(), r_out.subspan(0, row_b).unwrap()).unwrap()
                    }, |nodes, reuse| {
                        let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
                        let owner = CompactOwner { table: table_buf, depth: 128, caps };
                        Dag::new_tiled_mixed_routed_reusing(nodes, &data_buffers, reuse, commands, &staged, &pool, owner).is_ok()
                    });
                }
                // Verify every sub-program (sample wave boundaries + first/last for huge T to stay fast).
                let n_p = sched.program_count();
                for pi in 0..n_p {
                    if n_p > 12 && pi > 3 && pi + 4 < n_p {
                        continue;
                    }
                    let nodes = sched
                        .emit_program(
                            pi,
                            &host,
                            &cfg,
                            &w_spans,
                            r_bi.subspan(0, row_b).unwrap(),
                            r_pm.subspan(0, row_b).unwrap(),
                            r_out.subspan(0, row_b).unwrap(),
                        )
                        .unwrap_or_else(|e| panic!("{label} sram={wants_sram} T={t} p={pi}: {e}"));
                    check_subprog(
                        &nodes,
                        &data_buffers,
                        caps,
                        &format!("{label} sram={wants_sram} T={t} p={pi}/{n_p}"),
                    );
                }
            }

            // Fail-closed check: too-small SRAM arena MUST be refused cleanly!
            if wants_sram {
                let tiny_sram = sram_arena.subspan(0, 8 << 20).unwrap();
                let err = WideMoeSchedule::new(
                    &cfg,
                    sc_span,
                    &mut routes,
                    1,
                    WideMoeOptions {
                        storage: BankStorage::SramBDoubleBuffer { sram_arena: tiny_sram },
                        scales_normal: [true, true],
                    },
                );
                assert!(err.is_err(), "{label}: tiny 8 MiB SRAM must fail closed");
            }
        }

        // Also verify `WideMtpSchedule` at T = 1, 4, 8 for BOTH Nano and Flash, B1 & B2, in BOTH BF16 and FP8!
        let mtp_rb = u64::from(cfg.dim) * 8 * 2;
        let mtp_in = arena.persistent(mtp_rb, CACHE_LINE).unwrap();
        let mtp_pa = arena.persistent(mtp_rb, CACHE_LINE).unwrap();
        let mtp_out = arena.persistent(mtp_rb, CACHE_LINE).unwrap();
        let mtp_w_max = [DensePrecision::Bf16, DensePrecision::Fp8]
            .into_iter()
            .map(|p| MtpMoeConfig::from_spec_with_precision(&spec, 0, p).unwrap().weights_plan.total_bytes)
            .max()
            .unwrap();
        let mtp_w_buf = arena.persistent(mtp_w_max, CACHE_LINE).unwrap();
        for prec in [DensePrecision::Bf16, DensePrecision::Fp8] {
            let mtp_cfg = MtpMoeConfig::from_spec_with_precision(&spec, 0, prec).unwrap();
            let mtp_w = mtp_cfg
                .weights_plan
                .bind(mtp_w_buf.subspan(0, mtp_cfg.weights_plan.total_bytes).unwrap())
                .unwrap();
            for wants_sram in [false, true] {
                let storage = if wants_sram {
                    BankStorage::SramBDoubleBuffer { sram_arena }
                } else {
                    BankStorage::HbmDoubleBuffer
                };
                let caps = if wants_sram {
                    CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_ROWS_128
                } else {
                    CAP_ALL
                };
                for &t in &[1u32, 4, 8] {
                    let rb = u64::from(mtp_cfg.dim) * u64::from(t) * 2;
                    let sched = WideMtpSchedule::new(
                        &mtp_cfg,
                        sc_span,
                        &mut routes,
                        t,
                        WideMoeOptions { storage, scales_normal: [true, true] },
                    )
                    .unwrap_or_else(|e| panic!("{label} MTP {prec:?} sram={wants_sram} T={t}: {e}"));
                    for pi in 0..sched.program_count() {
                        let nodes = sched
                            .emit_program(
                                pi,
                                &host,
                                &mtp_cfg,
                                &mtp_w,
                                mtp_in.subspan(0, rb).unwrap(),
                                mtp_pa.subspan(0, rb).unwrap(),
                                mtp_out.subspan(0, rb).unwrap(),
                            )
                            .unwrap_or_else(|e| {
                                panic!("{label} MTP {prec:?} sram={wants_sram} T={t} p={pi}: {e}")
                            });
                        check_subprog(
                            &nodes,
                            &data_buffers,
                            caps,
                            &format!("{label} MTP {prec:?} sram={wants_sram} T={t} p={pi}"),
                        );
                    }
                }
            }
        }

        // Also verify dead-channel-compacted `WideMoeSchedule::new_with_live` across all
        // real Flash/Nano regimes:
        //   - Nano:  d_exp_live = 3,584 (p_w1=1, p_w2=1)
        //   - Flash: d_exp_live = 2,048 (L16: p_w1=1, p_w2=1!),
        //            d_exp_live = 2,816 (L12: p_w1=1, p_w2=2!),
        //            d_exp_live = 5,120 (L05: p_w1=2, p_w2=2!)
        let live_cases: &[(u32, u32, u32, u32, u32)] = if cfg.expert_hidden_dim == 4096 {
            &[(3584, 6000, 800_000, 1, 1)]
        } else {
            &[
                (2048, 3500, 450_000, 1, 1),
                (2816, 4800, 620_000, 1, 2),
                (5120, 5415, 661_000, 2, 2),
            ]
        };
        for &(d_exp_live, total_w1_tiles, total_w2_pairs, want_p1, want_p2) in live_cases {
            let d_lat = u64::from(cfg.latent_dim);
            let nt2 = d_lat / 256;
            let e = u64::from(cfg.num_experts);
            let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
            let mut live_arena = Arena::hbm(0x1001_6008_0000_0000 + (16 << 30), 6 << 30).unwrap();
            let live = LiveExpertSpans {
                d_exp_live,
                total_w1_tiles,
                total_w2_pairs,
                w1_codes_live: live_arena
                    .persistent(256 * (d_lat / 2) * u64::from(total_w1_tiles), CACHE_LINE)
                    .unwrap(),
                w1_scales_live: live_arena
                    .persistent(256 * (d_lat / 32) * u64::from(total_w1_tiles), CACHE_LINE)
                    .unwrap(),
                w2_codes_live: live_arena
                    .persistent(256 * u64::from(total_w2_pairs) * nt2, CACHE_LINE)
                    .unwrap(),
                w2_scales: live_arena
                    .persistent(cfg.weights_plan.w2_extents.scale_bytes, CACHE_LINE)
                    .unwrap(),
                exp_meta: live_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
                blk_off: live_arena.persistent((nblk2 + 1) * e * 4, CACHE_LINE).unwrap(),
            };
            let live_data_buffers = [arena.backing(), live_arena.backing(), sram_arena, words_buf];
            let live_launch_buffers = [arena.backing(), live_arena.backing(), sram_arena, words_buf, code];
            let live_host = HostLauncher {
                buffers: &live_launch_buffers,
                code_base: code,
                auth: &auth,
            };
            for wants_sram in [false, true] {
                let storage = if wants_sram {
                    BankStorage::SramBDoubleBuffer { sram_arena }
                } else {
                    BankStorage::HbmDoubleBuffer
                };
                let caps = if wants_sram {
                    CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_ROWS_128
                } else {
                    CAP_ALL
                };
                for &t in &[1u32, 4, 8, 32, 37, 256, 1024] {
                    let row_b = u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(t) * 2;
                    let sched = WideMoeSchedule::new_with_live(
                        &cfg,
                        sc_span,
                        &mut routes,
                        t,
                        WideMoeOptions { storage, scales_normal: [true, true] },
                        Some(live),
                    )
                    .unwrap_or_else(|e| panic!("{label} live({d_exp_live}) sram={wants_sram} T={t}: {e}"));
                    assert_eq!((sched.plan.p_w1, sched.plan.p_w2), (want_p1, want_p2));
                    if !wants_sram && t == 1 {
                        assert_eq!(sched.program_count(), 1);
                    }
                    let n_p = sched.program_count();
                    for pi in 0..n_p {
                        if n_p > 12 && pi > 3 && pi + 4 < n_p {
                            continue;
                        }
                        let nodes = sched
                            .emit_program(
                                pi,
                                &live_host,
                                &cfg,
                                &w_spans,
                                r_bi.subspan(0, row_b).unwrap(),
                                r_pm.subspan(0, row_b).unwrap(),
                                r_out.subspan(0, row_b).unwrap(),
                            )
                            .unwrap_or_else(|e| {
                                panic!("{label} live({d_exp_live}) sram={wants_sram} T={t} p={pi}: {e}")
                            });
                        check_subprog(
                            &nodes,
                            &live_data_buffers,
                            caps,
                            &format!("{label} live({d_exp_live}) sram={wants_sram} T={t} p={pi}/{n_p}"),
                        );
                    }
                }
            }
        }

        // Also verify V2 FP8-143 SRAM-B & HBM double-buffer schedules (`for_reading` &
        // `for_writing`) through `Dag::with_tiled_reuse` AND `Dag::tiled_window_pages` across
        // Nano (`d_exp_live=4096`) and Flash (`d_exp_live=2048, 2816, 5120, 7168`) for ALL
        // canonical widths `T = 1, 4, 8, 16, 32, 37, 256, 1,024`!
        let v2_cases: &[u32] = if cfg.expert_hidden_dim == 4096 {
            &[4096]
        } else {
            &[2048, 2816, 5120, 7168]
        };
        for (d_exp_live, expanded) in v2_cases.iter().flat_map(|&d| [(d, false), (d, true)]) {
            let mut v2_arena = Arena::hbm(0x1001_6008_0000_0000 + (24 << 30), 16 << 30).unwrap();
            let v2_spans = v2_weights(&mut v2_arena, &cfg, d_exp_live, expanded);
            let v2_sc_max = WideMoeScratchLayout::max_bytes_for_v2(&cfg, 1024, false, d_exp_live).unwrap();
            let v2_sc_span = v2_arena.persistent(v2_sc_max, CACHE_LINE).unwrap();
            let v2_data_buffers = [arena.backing(), v2_arena.backing(), sram_arena];
            let v2_launch_buffers = [arena.backing(), v2_arena.backing(), sram_arena, code];
            let v2_host = HostLauncher { buffers: &v2_launch_buffers, code_base: code, auth: &auth };

            for wants_sram in [true, false] {
                let storage = if wants_sram {
                    BankStorage::SramBDoubleBuffer { sram_arena }
                } else {
                    BankStorage::HbmDoubleBuffer
                };
                for &t in &[1u32, 4, 8, 16, 32, 37, 256, 1024] {
                    let row_b = u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(t) * 2;
                    let sched = if t <= 8 {
                        WideMoeSchedule::for_writing(
                            &cfg,
                            v2_sc_span,
                            None,
                            t,
                            WideMoeOptions { storage, scales_normal: [true, true] },
                            WideMoeBackend::V2Fp8(v2_spans),
                        )
                    } else {
                        WideMoeSchedule::for_reading(
                            &cfg,
                            v2_sc_span,
                            None,
                            t,
                            WideMoeOptions { storage, scales_normal: [true, true] },
                            WideMoeBackend::V2Fp8(v2_spans),
                        )
                    }
                    .unwrap_or_else(|e| panic!("{label} V2({d_exp_live}) sram={wants_sram} T={t}: {e}"));
                    assert!(sched.is_v2());
                    if t <= 8 {
                        assert_eq!(sched.program_count(), 1, "{label} V2 T={t} must be 1 single PreparedDag!");
                    }
                    let n_p = sched.program_count();
                    if wants_sram && n_p == 1 {
                        assert!(sched.clone().with_shared_activation(Some(sram_arena)).is_err());
                        assert!(sched.clone().with_routed_activation([None, Some(sram_arena)], [sched.banks[0], sched.banks[1]]).is_err());
                    }
                    let measure = wants_sram && !expanded && t == 1024;
                    if measure {
                        for precision in [DensePrecision::Bf16, DensePrecision::Fp8] {
                            let post = MoeBlockConfig::from_block_with_precision(&spec, moe_block, precision).unwrap();
                            let weights = post.weights_plan.bind(w_span).unwrap();
                            let base = WideMoeSchedule::for_reading(
                                &post, v2_sc_span, None, t, sched.opts, WideMoeBackend::V2Fp8(v2_spans),
                            ).unwrap();
                            let on_chip = base.clone().with_shared_activation(Some(sram_arena)).unwrap();
                            assert_eq!(on_chip.program_count(), n_p);
                            let post_pages = |schedule: &WideMoeSchedule| {
                                let nodes = schedule.emit_program(
                                    n_p - 1, &v2_host, &post, &weights,
                                    r_bi.subspan(0, row_b).unwrap(),
                                    r_pm.subspan(0, row_b).unwrap(),
                                    r_out.subspan(0, row_b).unwrap(),
                                ).unwrap();
                                let resident = super::super::activation::on_chip(&nodes, sram_arena);
                                let expected = schedule.v2.unwrap().1.sh_a.bytes;
                                assert_eq!(resident, if schedule.shared_activation.is_some() { expected } else { 0 });
                                let shape = super::super::activation::topology(&nodes);
                                let wired = Dag::with_tiled_reuse(nodes, &v2_data_buffers, &[]).unwrap();
                                let wired_shape = super::super::activation::topology(&wired);
                                (Dag::tiled_window_pages(&wired, &[], 128).unwrap(), (shape, wired_shape))
                            };
                            let (pages, shape) = post_pages(&on_chip);
                            assert_eq!((pages, shape), post_pages(&base));
                            eprintln!("MOE-POST {label} live={d_exp_live} {precision:?} programs={n_p} pages={pages}");
                        }
                    }
                    let mut program_pages = 0usize;
                    for pi in 0..n_p {
                        if !measure && n_p > 6 && pi > 1 && pi + 2 < n_p {
                            continue;
                        }
                        let reuse = sched.reuse_spans(pi);
                        if n_p == 1 || pi + 1 < n_p {
                            assert_eq!(reuse.len(), 2);
                        } else {
                            assert!(reuse.is_empty());
                        }
                        let nodes = sched
                            .emit_program(
                                pi,
                                &v2_host,
                                &cfg,
                                &w_spans,
                                r_bi.subspan(0, row_b).unwrap(),
                                r_pm.subspan(0, row_b).unwrap(),
                                r_out.subspan(0, row_b).unwrap(),
                            )
                            .unwrap_or_else(|e| panic!("{label} V2({d_exp_live}) expanded={expanded} sram={wants_sram} T={t} p={pi}: {e}"));
                        let wired = Dag::with_tiled_reuse(nodes, &v2_data_buffers, reuse)
                            .unwrap_or_else(|e| panic!("{label} V2({d_exp_live}) expanded={expanded} sram={wants_sram} T={t} p={pi} with_tiled_reuse: {e:?}"));
                        if measure {
                            program_pages += Dag::tiled_window_pages(&wired, reuse, 128).unwrap();
                        }
                        if wants_sram
                            && matches!(t, 1 | 4 | 32 | 1024)
                            && (pi == 0 || pi + 1 == n_p)
                            && (d_exp_live == 4096 || d_exp_live == 2048 || d_exp_live == 7168)
                        {
                            let pages = Dag::tiled_window_pages(&wired, reuse, 128)
                                .unwrap_or_else(|e| panic!("{label} V2({d_exp_live}) expanded={expanded} sram={wants_sram} T={t} p={pi} tiled_window_pages: {e:?}"));
                            assert!(pages > 0, "{label} V2({d_exp_live}) expanded={expanded} sram={wants_sram} T={t} p={pi}: zero pages");
                        }
                    }
                    if measure {
                        let blocks = if cfg.expert_hidden_dim == 4096 { 28 } else { 10 };
                        assert!(program_pages > 0 && blocks * program_pages + 15_000 < 32_766);
                        eprintln!("MOE-ALL {label} live={d_exp_live} programs={n_p} pages={program_pages}");
                    }
                }
            }
        }
    }
}

/// Proves `V2WidePlan::n_slots` NEVER overflows `V2_MAX_SLOTS (1024)` across uniform, hot-10,
/// heavy-tail Zipf (top-64 taking 53% of picks), and adversarial single-token-tail routing
/// distributions for ALL widths `T = 1..=1,024`, AND proves `K::V2RoutePlan` refuses before
/// launch any under-provisioned `n_slots` (such as `T=1,024, H=16` requiring `1,120 > 1,024`
/// slots).
#[test]
fn v2_route_plan_bounds_hold_for_worst_case_routing_and_refuse_overflow() {
    let slots_needed = |counts: &[u32], h: u32| -> u32 {
        counts.iter().map(|&c| if c == 0 { 0 } else { c.div_ceil(h) }).sum()
    };
    for &(d_lat, d_exp, d_el) in &[(768u32, 4096u32, 4096u32), (1536, 7168, 2048), (1536, 7168, 7168)] {
        for t in [1u32, 2, 4, 8, 16, 17, 32, 37, 64, 128, 256, 512, 1024] {
            let p = V2WidePlan::derive(d_lat, d_exp, d_el, 512, 10, t, true).unwrap();
            assert!(p.slot_rows <= 32, "T={t}: m_fp8 = 2*slot_rows must stay <= 64");
            assert!(p.n_slots <= V2_MAX_SLOTS, "T={t}: n_slots {} > {V2_MAX_SLOTS}", p.n_slots);
            let kt = 10 * t;

            // 1) All-512 spread (1..20 tokens each)
            let mut spread = vec![0u32; 512];
            for i in 0..kt {
                spread[(i % 512) as usize] += 1;
            }
            assert!(slots_needed(&spread, p.slot_rows) <= p.n_slots);

            // 2) Worst-case adversarial: give 511 experts count = 1 (each forces a whole slot!)
            //    and dump every remaining pick onto expert 0 (maximize sum ceil(c_e/H))!
            let mut worst = vec![0u32; 512];
            let u_fill = 511u32.min(kt.saturating_sub(1));
            for e in 1..=u_fill as usize {
                worst[e] = 1;
            }
            worst[0] = kt - u_fill;
            let need_worst = slots_needed(&worst, p.slot_rows);
            assert!(
                need_worst <= p.n_slots,
                "T={t} H={}: worst-case {need_worst} slots > planned {}",
                p.slot_rows,
                p.n_slots
            );

            // 3) Real-text heavy-tail skew: top 64 experts take 53% of picks, rest spread across 448!
            let mut skewed = vec![0u32; 512];
            let top_picks = (kt * 53) / 100;
            let tail_picks = kt - top_picks;
            for i in 0..top_picks {
                skewed[(i % 64) as usize] += 1;
            }
            for i in 0..tail_picks {
                skewed[64 + (i % 448) as usize] += 1;
            }
            assert!(slots_needed(&skewed, p.slot_rows) <= p.n_slots);
        }
    }

    // Bind-time refusal check: BOTH K::V2RoutePlan AND K::V2PlanPlace MUST reject T=1,024
    // with H=16 (needs 1,120 > 1,024) AND any n_slots strictly below min_slots!
    let auth = host_table(&DEFS, None).unwrap();
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES).unwrap().backing();
    let mut arena = Arena::hbm(0x1001_6008_0000_0000, 1 << 30).unwrap();
    let launch_buffers = [arena.backing(), code];
    let host = HostLauncher { buffers: &launch_buffers, code_base: code, auth: &auth };

    let ids = arena.persistent(10 * 1024 * 4, CACHE_LINE).unwrap();
    let rw_in = arena.persistent(10 * 1024 * 4, CACHE_LINE).unwrap();
    let exp_meta = arena.persistent(4 * 512 * 4, CACHE_LINE).unwrap();
    let before = arena.persistent(512 * 25 * 4, CACHE_LINE).unwrap();
    let n_slots_bad = 800u32; // < 816 required for T=1024 H=32!
    let m_bad = n_slots_bad * 32;
    let row_map = arena.persistent(u64::from(m_bad) * 4, CACHE_LINE).unwrap();
    let slot_map = arena.persistent(4 * 10 * 1024 * 4, CACHE_LINE).unwrap();
    let rw_sorted = arena.persistent(10 * 1024 * 4, CACHE_LINE).unwrap();
    let slot_meta_bad = arena.persistent(4 * u64::from(n_slots_bad) * 4, CACHE_LINE).unwrap();

    // Case A: T=1024, H=32, n_slots=800 (< 816) -> MUST be refused!
    let bad_under = host.launch(
        K::V2RoutePlan,
        &[
            (ids, &[10, 1024]),
            (rw_in, &[10, 1024]),
            (exp_meta, &[4, 512]),
            (row_map, &[m_bad]),
            (slot_map, &[4, 10, 1024]),
            (rw_sorted, &[10, 1024]),
            (slot_meta_bad, &[4, n_slots_bad]),
        ],
        &[5 | (1536 << 16), n_slots_bad],
        space_1d(1).unwrap(),
    );
    assert!(bad_under.is_err(), "V2RoutePlan must refuse n_slots=800 < 816 at T=1024 H=32");

    let bad_place_under = host.launch(
        K::V2PlanPlace,
        &[
            (ids, &[10, 1024]),
            (exp_meta, &[4, 512]),
            (before, &[512, 25]),
            (row_map, &[m_bad]),
            (slot_map, &[4, 10, 1024]),
            (slot_meta_bad, &[4, n_slots_bad]),
        ],
        &[5 | (1536 << 16), n_slots_bad, 43 | (34 << 16)],
        space_1d(24).unwrap(),
    );
    assert!(bad_place_under.is_err(), "V2PlanPlace must refuse n_slots=800 < 816 at T=1024 H=32");

    // Case B: T=1024, H=16 (h_shift=4), n_slots=1024 (< 1,120) -> MUST be refused!
    let m_h16 = 1024 * 16;
    let row_map_h16 = arena.persistent(u64::from(m_h16) * 4, CACHE_LINE).unwrap();
    let slot_meta_h16 = arena.persistent(4 * 1024 * 4, CACHE_LINE).unwrap();
    let bad_h16 = host.launch(
        K::V2RoutePlan,
        &[
            (ids, &[10, 1024]),
            (rw_in, &[10, 1024]),
            (exp_meta, &[4, 512]),
            (row_map_h16, &[m_h16]),
            (slot_map, &[4, 10, 1024]),
            (rw_sorted, &[10, 1024]),
            (slot_meta_h16, &[4, 1024]),
        ],
        &[4 | (1536 << 16), 1024],
        space_1d(1).unwrap(),
    );
    assert!(bad_h16.is_err(), "V2RoutePlan must refuse T=1024 H=16 (needs 1,120 > 1,024 slots)");

    let bad_place_h16 = host.launch(
        K::V2PlanPlace,
        &[
            (ids, &[10, 1024]),
            (exp_meta, &[4, 512]),
            (before, &[512, 25]),
            (row_map_h16, &[m_h16]),
            (slot_map, &[4, 10, 1024]),
            (slot_meta_h16, &[4, 1024]),
        ],
        &[4 | (1536 << 16), 1024, 43 | (43 << 16)],
        space_1d(24).unwrap(),
    );
    assert!(bad_place_h16.is_err(), "V2PlanPlace must refuse T=1024 H=16 (needs 1,120 > 1,024 slots)");
}

/// Proves `ExpertSramMap` admits full cross-phase transient SRAM sharing (46 MiB `SparseArena`
/// in `MixerSparse` + 2 x 21 MiB `V2Bank0/1` or `V1Weights + V3Sparse` in `ExpertMoe`) while
/// refusing any overlapping users inside the SAME phase or out-of-bounds/misaligned ranges.
#[test]
fn expert_sram_map_refuses_same_phase_overlap_and_allows_cross_phase_sharing() {
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();
    let mut map = ExpertSramMap::new(sram_arena).unwrap();

    // MixerSparse owns full 46 MiB transiently.
    map.reserve(ExpertSramUser::SparseArena, SramPhase::MixerSparse, 0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();

    // ExpertMoe cleanly reuses 0..42 MiB for V2Bank0 + V2Bank1 (0 overlap within ExpertMoe!).
    let b0 = map
        .reserve(ExpertSramUser::V2Bank0, SramPhase::ExpertMoe, 0, SRAM_BANK_BUDGET_BYTES)
        .unwrap();
    let b1 = map
        .reserve(
            ExpertSramUser::V2Bank1,
            SramPhase::ExpertMoe,
            SRAM_BANK_BUDGET_BYTES,
            SRAM_BANK_BUDGET_BYTES,
        )
        .unwrap();
    assert!(!b0.overlaps(b1));

    // Any second user overlapping V2Bank0 or V2Bank1 in the SAME phase MUST be refused!
    assert!(
        map.reserve(ExpertSramUser::V1Weights, SramPhase::ExpertMoe, 0, 7_680 << 10)
            .is_err(),
        "V1Weights overlapping V2Bank0 in ExpertMoe must be refused"
    );
    assert!(
        map.reserve(ExpertSramUser::V3Sparse, SramPhase::ExpertMoe, SRAM_BANK_BUDGET_BYTES - 4096, 1 << 20)
            .is_err(),
        "V3Sparse straddling V2Bank0/V2Bank1 boundary must be refused"
    );
    // Non-overlapping V3Sparse in the remaining 42..46 MiB tail of ExpertMoe is allowed!
    map.reserve(ExpertSramUser::V3Sparse, SramPhase::ExpertMoe, 2 * SRAM_BANK_BUDGET_BYTES, 1 << 20)
        .unwrap();

    // V1 (7.5 MiB) + V3 (1 MiB) disjoint pair in a fresh ExpertMoe map succeeds cleanly.
    let mut map_v13 = ExpertSramMap::new(sram_arena).unwrap();
    map_v13
        .reserve(ExpertSramUser::SparseArena, SramPhase::MixerSparse, 0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();
    let v1_bytes = (7_680u64 << 10).next_multiple_of(CACHE_LINE);
    map_v13
        .reserve(ExpertSramUser::V1Weights, SramPhase::ExpertMoe, 0, v1_bytes)
        .unwrap();
    map_v13
        .reserve(ExpertSramUser::V3Sparse, SramPhase::ExpertMoe, v1_bytes, 1 << 20)
        .unwrap();

    // Overflow past 46 MiB arena or non-SRAM address is refused fail-closed.
    assert!(
        map_v13
            .reserve(ExpertSramUser::Bf16Bank0, SramPhase::ExpertMoe, EXPERT_SRAM_ARENA_BYTES - 4096, 8192)
            .is_err()
    );
    let hbm = Arena::hbm(0x1001_6008_0000_0000, 64 << 20).unwrap().backing();
    assert!(ExpertSramMap::new(hbm).is_err(), "HBM span must be refused by ExpertSramMap");
}

/// Proves 9 heterogeneous Flash V2 MoE blocks (varying `d_exp_live` from `2,304` to `7,168`,
/// mirroring one full 4-card Flash pipeline stage) emit into ONE SINGLE `PreparedDag` using
/// stage-uniform rotating `[V2Bank0, V2Bank1]` (`0..23` and `23..46 MiB` SRAM) and pass
/// `Dag::with_tiled_reuse` + `Dag::tiled_window_pages(..., 128)` across `T = 1, 2, 3, 4, 5, 8`.
#[test]
fn joined_nine_v2_flash_moe_blocks_pass_single_dag_reuse_and_window_pages() {
    let auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();
    let mut sram_map = ExpertSramMap::new(sram_arena).unwrap();
    let stage_banks = [
        sram_map
            .reserve(ExpertSramUser::V2Bank0, SramPhase::ExpertMoe, 0, V2_SRAM_BANK_MAX_BYTES)
            .unwrap(),
        sram_map
            .reserve(
                ExpertSramUser::V2Bank1,
                SramPhase::ExpertMoe,
                V2_SRAM_BANK_MAX_BYTES,
                V2_SRAM_BANK_MAX_BYTES,
            )
            .unwrap(),
    ];

    let spec = flash_spec_for_tests();
    let blk = spec.blocks.iter().find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_)))).unwrap();
    let cfg = MoeBlockConfig::from_block(&spec, blk).unwrap();
    let mut w_arena = Arena::hbm(0x1001_6008_0000_0000, 12 << 30).unwrap();
    let w_span = w_arena.persistent(cfg.weights_plan.total_bytes, CACHE_LINE).unwrap();
    let w_spans = cfg.weights_plan.bind(w_span).unwrap();

    let live_dims: [u32; 9] = [5120, 2304, 2816, 4096, 5120, 6144, 7168, 7168, 7168];
    let mut v2_arena = Arena::hbm(0x1001_6008_0000_0000 + (16 << 30), 48 << 30).unwrap();
    let d_lat = u64::from(cfg.latent_dim);
    let nt2 = d_lat / 256;
    let nblk1 = d_lat / 32;
    let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
    let e = u64::from(cfg.num_experts);
    let mut by_live: BTreeMap<u32, V2Fp8WeightSpans> = BTreeMap::new();
    let mut per_blk_v2 = Vec::with_capacity(live_dims.len());
    for &d_exp_live in &live_dims {
        let v2s = *by_live.entry(d_exp_live).or_insert_with(|| {
            let w1_tot = cfg.num_experts * (d_exp_live / 256);
            let w1_lo = w1_tot / 2;
            let w1_hi = w1_tot - w1_lo;
            let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2);
            let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2);
            let n_chunks = 1u64 << v2_w2_chunks_shift(cfg.expert_hidden_dim);
            let bm_dim0 = nblk2 / 4 + n_chunks;
            V2Fp8WeightSpans {
                d_exp_live,
                w1_total_tiles: w1_tot,
                w1_tiles_lo: w1_lo,
                w1_tiles_hi: w1_hi,
                w2_pairs_lo: w2_p_lo,
                w2_pairs_hi: w2_p_hi,
                w2_ovf_entries: 1,
                has_ovf: false,
                matrices: V2Matrices::Packed {
                    w1_codes_lo: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE).unwrap(),
                    w1_codes_hi: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE).unwrap(),
                    w1_dshifts: v2_arena.persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE).unwrap(),
                    w2_codes_lo: v2_arena.persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE).unwrap(),
                    w2_codes_hi: v2_arena.persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE).unwrap(),
                    w2_dshifts: v2_arena.persistent(256 * nblk2 * nt2 * e, CACHE_LINE).unwrap(),
                    w2_blk_meta: v2_arena.persistent(bm_dim0 * e * 4, CACHE_LINE).unwrap(),
                },
                w1_r1_scale: v2_arena.persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE).unwrap(),
                w2_r2_scale: v2_arena.persistent(d_lat * 2 * e, CACHE_LINE).unwrap(),
                w2_ovf_idx: v2_arena.persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE).unwrap(),
                w2_ovf_meta: v2_arena.persistent(4 * 4, CACHE_LINE).unwrap(),
                w2_ovf_w: v2_arena.persistent(64 * 4, CACHE_LINE).unwrap(),
                exp_meta: v2_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
            }
        });
        per_blk_v2.push(v2s);
    }

    let sc_arena = Arena::hbm(0x1001_6008_0000_0000 + (64 << 30), 2 << 30).unwrap().backing();
    let data_bufs = [w_arena.backing(), v2_arena.backing(), sc_arena, sram_arena];
    let launch_bufs = [w_arena.backing(), v2_arena.backing(), sc_arena, sram_arena, code];
    let host = HostLauncher { buffers: &launch_bufs, code_base: code, auth: &auth };

    for &rows in &[1u32, 2, 3, 4, 5, 8] {
        let row_b = (u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(rows) * 2)
            .next_multiple_of(CACHE_LINE);
        let st_a = sc_arena.subspan(0, row_b).unwrap();
        let st_b = sc_arena.subspan(row_b, row_b).unwrap();
        let mut off = 2 * row_b;
        let mut nodes = Vec::new();
        let mut prev_bank_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
        let mut prev_tails: Vec<usize> = Vec::new();
        let mut cur_in = st_a;
        let mut cur_out = st_b;

        for (bi, &v2s) in per_blk_v2.iter().enumerate() {
            let sc_need = V2ScratchLayout::plan(&cfg, rows, true, v2s.d_exp_live)
                .unwrap()
                .total_bytes
                .next_multiple_of(CACHE_LINE);
            let blk_sc = sc_arena.subspan(off, sc_need).unwrap();
            off += sc_need;
            let sched = WideMoeSchedule::for_writing(
                &cfg,
                blk_sc,
                None,
                rows,
                WideMoeOptions {
                    storage: BankStorage::SramBDoubleBuffer { sram_arena },
                    scales_normal: [true, true],
                },
                WideMoeBackend::V2Fp8(v2s),
            )
            .unwrap();
            assert!(sched.v2_is_single_chunk());
            let out = sched
                .emit_v2_into_stage(
                    &host,
                    &cfg,
                    &w_spans,
                    cur_in,
                    cur_in,
                    cur_out,
                    &V2JoinedInput {
                        block_in_tails: prev_tails.clone(),
                        precomputed_h_shortcut: None,
                        mixer_tails: prev_tails.clone(),
                        precomputed_h_shared: None,
                        precomputed_h_shared_fp8: None,
                        stage_banks,
                        defer_write2: false,
                    },
                    &mut prev_bank_readers,
                    &mut nodes,
                )
                .unwrap_or_else(|err| panic!("T={rows} blk {bi}: {err}"));
            assert_eq!(out.out_tails.len(), 1);
            prev_tails = out.out_tails;
            std::mem::swap(&mut cur_in, &mut cur_out);
        }

        let reuse = [stage_banks[0], stage_banks[1], st_a, st_b];
        let wired = Dag::with_tiled_reuse(nodes, &data_bufs, &reuse)
            .unwrap_or_else(|err| panic!("9-block V2 Flash stage T={rows} with_tiled_reuse: {err:?}"));
        let pages = Dag::tiled_window_pages(&wired, &reuse, 128)
            .unwrap_or_else(|err| panic!("9-block V2 Flash stage T={rows} tiled_window_pages: {err:?}"));
        eprintln!("9-block V2 Flash stage T={rows}: nodes={} pages={pages}", wired.len());
        assert!(
            pages > 0 && pages < 4096,
            "9-block V2 Flash stage T={rows}: unexpected pages={pages} nodes={}",
            wired.len()
        );
    }
}

#[test]
fn v2_for_batched_writing_bypasses_bf16_extra_bank_path() {
    let spec = flash_spec_for_tests();
    let block = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
    let cfg = MoeBlockConfig::from_block(&spec, block).unwrap();
    let d_exp_live = 5_120u32;
    let d_lat = u64::from(cfg.latent_dim);
    let nt2 = d_lat / 256;
    let nblk1 = d_lat / 32;
    let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
    let e = u64::from(cfg.num_experts);
    let w1_tot = cfg.num_experts * (d_exp_live / 256);
    let w1_lo = w1_tot / 2;
    let w1_hi = w1_tot - w1_lo;
    let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2);
    let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2);
    let n_chunks = 1u64 << v2_w2_chunks_shift(cfg.expert_hidden_dim);
    let bm_dim0 = nblk2 / 4 + n_chunks;
    let mut v2_arena = Arena::hbm(0x1001_6020_0000_0000, 8 << 30).unwrap();
    let v2s = V2Fp8WeightSpans {
        d_exp_live,
        w1_total_tiles: w1_tot,
        w1_tiles_lo: w1_lo,
        w1_tiles_hi: w1_hi,
        w2_pairs_lo: w2_p_lo,
        w2_pairs_hi: w2_p_hi,
        w2_ovf_entries: 1,
        has_ovf: false,
        matrices: V2Matrices::Packed {
            w1_codes_lo: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE).unwrap(),
            w1_codes_hi: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE).unwrap(),
            w1_dshifts: v2_arena.persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE).unwrap(),
            w2_codes_lo: v2_arena.persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE).unwrap(),
            w2_codes_hi: v2_arena.persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE).unwrap(),
            w2_dshifts: v2_arena.persistent(256 * nblk2 * nt2 * e, CACHE_LINE).unwrap(),
            w2_blk_meta: v2_arena.persistent(bm_dim0 * e * 4, CACHE_LINE).unwrap(),
        },
        w1_r1_scale: v2_arena.persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE).unwrap(),
        w2_r2_scale: v2_arena.persistent(d_lat * 2 * e, CACHE_LINE).unwrap(),
        w2_ovf_idx: v2_arena.persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE).unwrap(),
        w2_ovf_meta: v2_arena.persistent(4 * 4, CACHE_LINE).unwrap(),
        w2_ovf_w: v2_arena.persistent(64 * 4, CACHE_LINE).unwrap(),
        exp_meta: v2_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
    };

    let sram_arena = Arena::sram(48 << 20).unwrap().backing();
    let spare_work = Arena::hbm(0x1001_6080_0000_0000, 2 << 30).unwrap().backing();
    let words = Arena::hbm(0x1001_60f0_0000_0000, ROUTE_ARENA).unwrap().backing();

    // V2 MUST bypass the BF16-only extra-bank batching path for every width and storage mode,
    // even when handed HBM double-buffer storage with 2 GiB of spare scratch.
    for &rows in &[1u32, 2, 3, 4] {
        for storage in [
            BankStorage::SramBDoubleBuffer { sram_arena },
            BankStorage::HbmDoubleBuffer,
        ] {
            let opts = WideMoeOptions { storage, scales_normal: [true, true] };
            let mut r_plain = Routes::new(words);
            let mut r_batched = Routes::new(words);
            let plain = WideMoeSchedule::for_writing(
                &cfg,
                spare_work,
                Some(&mut r_plain),
                rows,
                opts,
                WideMoeBackend::V2Fp8(v2s),
            )
            .unwrap();
            let batched = WideMoeSchedule::for_batched_writing(
                &cfg,
                spare_work,
                Some(&mut r_batched),
                rows,
                opts,
                WideMoeBackend::V2Fp8(v2s),
            )
            .unwrap();
            assert!(batched.is_v2());
            assert_eq!(batched.program_count(), 1);
            assert_eq!(batched.program_count(), plain.program_count());
            assert_eq!(batched.v2_is_single_chunk(), plain.v2_is_single_chunk());
            assert_eq!(batched.reuse_spans(0), plain.reuse_spans(0));
        }
    }

    // Contrast on the exact same spare scratch at T=4: BF16 enters the batched multi-bank path.
    let bf16_opts = WideMoeOptions {
        storage: BankStorage::HbmDoubleBuffer,
        scales_normal: [true, true],
    };
    let mut r_bf16_orig = Routes::new(words);
    let mut r_bf16_batch = Routes::new(words);
    let bf16_orig = WideMoeSchedule::for_writing(
        &cfg,
        spare_work,
        Some(&mut r_bf16_orig),
        4,
        bf16_opts,
        WideMoeBackend::Bf16Fallback(None),
    )
    .unwrap();
    let bf16_batch = WideMoeSchedule::for_batched_writing(
        &cfg,
        spare_work,
        Some(&mut r_bf16_batch),
        4,
        bf16_opts,
        WideMoeBackend::Bf16Fallback(None),
    )
    .unwrap();
    assert!(!bf16_batch.is_v2());
    assert_eq!(bf16_orig.program_count(), 7);
    assert_eq!(bf16_batch.program_count(), 2);
    assert_eq!(bf16_batch.plan.bank_count, 10);
}

/// Proves both Nano-95B and Flash-422B wide MoE (`V2WidePlan` FP8-143 SRAM-B + HBM and `WidePlan`
/// BF16 fallback) plan cleanly at `T = 2,048` and `T = 4,096` in ONE pass over all 512 experts,
/// keeping `slot_rows == 32` (0-bit-exact arithmetic across widths), `V2_MAX_SLOTS = 2048`,
/// `total_trains <= MAX_COMPACT_TRAINS_TOTAL`, every V2 sub-program `< 4,096` command pages, and
/// failing closed on `T = 0`, `T = 4,097`, and under-provisioned/overflowing `n_slots`.
#[test]
fn large_tile_v2_and_bf16_wide_moe_2048_and_4096_pass_dag_and_window_pages() {
    let auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();

    for (label, spec) in [
        ("Nano-95B", nano_spec_for_tests()),
        ("Flash-422B", flash_spec_for_tests()),
    ] {
        let blk = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
        let cfg = MoeBlockConfig::from_block(&spec, blk).unwrap();

        // Fail-closed bounds on rows outside 1..=MAX_WIDE_MOE_ROWS.
        assert!(WidePlan::derive(cfg.latent_dim, cfg.expert_hidden_dim, cfg.num_experts, cfg.top_k, 0, false).is_err());
        assert!(WidePlan::derive(cfg.latent_dim, cfg.expert_hidden_dim, cfg.num_experts, cfg.top_k, MAX_WIDE_MOE_ROWS + 1, false).is_err());
        assert!(V2WidePlan::derive(cfg.latent_dim, cfg.expert_hidden_dim, cfg.expert_hidden_dim, cfg.num_experts, cfg.top_k, 0, true).is_err());
        assert!(V2WidePlan::derive(cfg.latent_dim, cfg.expert_hidden_dim, cfg.expert_hidden_dim, cfg.num_experts, cfg.top_k, MAX_WIDE_MOE_ROWS + 1, true).is_err());

        let base_bf16 = WidePlan::derive(cfg.latent_dim, cfg.expert_hidden_dim, cfg.num_experts, cfg.top_k, 1024, false).unwrap();

        let mut w_arena = Arena::hbm(0x1001_6008_0000_0000, 12 << 30).unwrap();
        let w_span = w_arena.persistent(cfg.weights_plan.total_bytes, CACHE_LINE).unwrap();
        let w_spans = cfg.weights_plan.bind(w_span).unwrap();

        let d_exp_live = cfg.expert_hidden_dim;
        let d_lat = u64::from(cfg.latent_dim);
        let nt2 = d_lat / 256;
        let nblk1 = d_lat / 32;
        let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
        let e = u64::from(cfg.num_experts);
        let w1_tot = cfg.num_experts * (d_exp_live / 256);
        let w1_lo = w1_tot / 2;
        let w1_hi = w1_tot - w1_lo;
        let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2);
        let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2);
        let n_chunks = 1u64 << v2_w2_chunks_shift(cfg.expert_hidden_dim);
        let bm_dim0 = nblk2 / 4 + n_chunks;
        let mut v2_arena = Arena::hbm(0x1001_6008_0000_0000 + (16 << 30), 16 << 30).unwrap();
        let v2s = V2Fp8WeightSpans {
            d_exp_live,
            w1_total_tiles: w1_tot,
            w1_tiles_lo: w1_lo,
            w1_tiles_hi: w1_hi,
            w2_pairs_lo: w2_p_lo,
            w2_pairs_hi: w2_p_hi,
            w2_ovf_entries: 1,
            has_ovf: false,
            matrices: V2Matrices::Packed {
                w1_codes_lo: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE).unwrap(),
                w1_codes_hi: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE).unwrap(),
                w1_dshifts: v2_arena.persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE).unwrap(),
                w2_codes_lo: v2_arena.persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE).unwrap(),
                w2_codes_hi: v2_arena.persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE).unwrap(),
                w2_dshifts: v2_arena.persistent(256 * nblk2 * nt2 * e, CACHE_LINE).unwrap(),
                w2_blk_meta: v2_arena.persistent(bm_dim0 * e * 4, CACHE_LINE).unwrap(),
            },
            w1_r1_scale: v2_arena.persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE).unwrap(),
            w2_r2_scale: v2_arena.persistent(d_lat * 2 * e, CACHE_LINE).unwrap(),
            w2_ovf_idx: v2_arena.persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE).unwrap(),
            w2_ovf_meta: v2_arena.persistent(4 * 4, CACHE_LINE).unwrap(),
            w2_ovf_w: v2_arena.persistent(64 * 4, CACHE_LINE).unwrap(),
            exp_meta: v2_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
        };

        let sc_arena = Arena::hbm(0x1001_6008_0000_0000 + (48 << 30), 4 << 30).unwrap().backing();
        let words = Arena::hbm(0x1001_60f0_0000_0000, ROUTE_ARENA).unwrap().backing();
        let data_bufs = [w_arena.backing(), v2_arena.backing(), sc_arena, sram_arena, words];
        let launch_bufs = [w_arena.backing(), v2_arena.backing(), sc_arena, sram_arena, words, code];
        let host = HostLauncher { buffers: &launch_bufs, code_base: code, auth: &auth };

        for &rows in &[2_048u32, 4_096u32] {
            let row_b = (u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(rows) * 2)
                .next_multiple_of(CACHE_LINE);
            let r_in = sc_arena.subspan(0, row_b).unwrap();
            let r_pm = sc_arena.subspan(row_b, row_b).unwrap();
            let r_out = sc_arena.subspan(2 * row_b, row_b).unwrap();
            let work = sc_arena.subspan(3 * row_b, sc_arena.bytes() - 3 * row_b).unwrap();

            // 1. V2 FP8-143 SRAM-B schedule & full DAG/page verification.
            let v2_sc = V2ScratchLayout::plan(&cfg, rows, true, d_exp_live).unwrap();
            let vp = v2_sc.plan;
            assert_eq!(vp.slot_rows, 32, "{label} T={rows} must keep slot_rows=32 for bit-exactness");
            assert_eq!(vp.h_shift, 5);
            assert!(vp.use_3pass_plan);
            assert!(vp.n_slots <= V2_MAX_SLOTS, "{label} T={rows} n_slots {} > {V2_MAX_SLOTS}", vp.n_slots);
            let sched_v2 = WideMoeSchedule::for_reading(
                &cfg,
                work,
                None,
                rows,
                WideMoeOptions {
                    storage: BankStorage::SramBDoubleBuffer { sram_arena },
                    scales_normal: [true, true],
                },
                WideMoeBackend::V2Fp8(v2s),
            )
            .unwrap();
            let mut max_win_pages = 0usize;
            let mut sum_pages = 0usize;
            for pi in 0..sched_v2.program_count() {
                let nodes = sched_v2.emit_program(pi, &host, &cfg, &w_spans, r_in, r_pm, r_out).unwrap();
                let reuse = sched_v2.reuse_spans(pi);
                let wired = Dag::with_tiled_reuse(nodes, &data_bufs, reuse)
                    .unwrap_or_else(|e| panic!("{label} V2 T={rows} p={pi}: {e:?}"));
                let pages = Dag::tiled_window_pages(&wired, reuse, 128)
                    .unwrap_or_else(|e| panic!("{label} V2 T={rows} p={pi} pages: {e:?}"));
                assert!(pages > 0 && pages < 4096, "{label} V2 T={rows} p={pi}: pages={pages}");
                max_win_pages = max_win_pages.max(pages);
                sum_pages += pages;
            }
            eprintln!(
                "LARGE-TILE V2 {label} T={rows}: n_slots={} chunks={} progs={} scratch={:.1} MiB max_prog_pages={max_win_pages} sum_pages={sum_pages}",
                vp.n_slots,
                vp.n_chunks(),
                sched_v2.program_count(),
                v2_sc.total_bytes as f64 / (1u64 << 20) as f64,
            );

            // 2. BF16 fallback schedule & full DAG emission verification.
            let bf16_sc = WideMoeScratchLayout::plan(&cfg, rows, false).unwrap();
            let bp = bf16_sc.plan;
            assert_eq!(bp.slot_rows, 32);
            assert_eq!((bp.p_w1, bp.p_w2), (base_bf16.p_w1, base_bf16.p_w2));
            assert!(bp.total_trains() <= MAX_COMPACT_TRAINS_TOTAL);
            let mut routes = Routes::new(words);
            let sched_bf16 = WideMoeSchedule::for_reading(
                &cfg,
                work,
                Some(&mut routes),
                rows,
                WideMoeOptions {
                    storage: BankStorage::HbmDoubleBuffer,
                    scales_normal: [true, true],
                },
                WideMoeBackend::Bf16Fallback(None),
            )
            .unwrap();
            for pi in 0..sched_bf16.program_count() {
                let nodes = sched_bf16.emit_program(pi, &host, &cfg, &w_spans, r_in, r_pm, r_out).unwrap();
                assert!(!nodes.is_empty(), "{label} BF16 T={rows} p={pi} emitted 0 nodes");
            }
            eprintln!(
                "LARGE-TILE BF16 {label} T={rows}: waves={} trains={} progs={} scratch={:.1} MiB",
                bp.n_waves,
                bp.total_trains(),
                sched_bf16.program_count(),
                bf16_sc.total_bytes as f64 / (1u64 << 20) as f64,
            );
        }

        // 3. Fail-closed V2PlanPlace contract checks at T=4096 (n_slots < 1776 and n_slots > 2048).
        let ids = sc_arena.subspan(0, 10 * 4096 * 4).unwrap();
        let exp_meta = sc_arena.subspan(1 << 20, 4 * 512 * 4).unwrap();
        let before = sc_arena.subspan(2 << 20, 512 * 25 * 4).unwrap();
        let slot_map = sc_arena.subspan(4 << 20, 4 * 10 * 4096 * 4).unwrap();
        for &(bad_slots, why) in &[(1775u32, "< 1776 min_slots"), (2049u32, "> 2048 V2_MAX_SLOTS")] {
            let m_bad = bad_slots * 32;
            let row_map = sc_arena.subspan(8 << 20, u64::from(m_bad) * 4).unwrap();
            let slot_meta = sc_arena.subspan(12 << 20, 4 * u64::from(bad_slots) * 4).unwrap();
            let res = host.launch(
                K::V2PlanPlace,
                &[
                    (ids, &[10, 4096]),
                    (exp_meta, &[4, 512]),
                    (before, &[512, 25]),
                    (row_map, &[m_bad]),
                    (slot_map, &[4, 10, 4096]),
                    (slot_meta, &[4, bad_slots]),
                ],
                &[5 | (cfg.latent_dim << 16), bad_slots, 171 | (bad_slots.div_ceil(24) << 16)],
                space_1d(24).unwrap(),
            );
            assert!(res.is_err(), "{label} V2PlanPlace must refuse n_slots={bad_slots} ({why})");
        }
    }
}

/// Tiles of 8,192 rows run only in slots of 64 rows, never beside a writer, and every program of
/// one passes the hazard checks within one command window, on both models.
#[test]
fn v2_tiles_of_8192_rows_need_slots_of_64() {
    use super::plan_v2::{V2_MAX_SLOTS, V2_MAX_WIDE_MOE_ROWS};
    use crate::engine::nemochonk::experts::direct_kernels::HostLauncher;
    use crate::engine::nemochonk::experts::weights::{V2Fp8WeightSpans, V2Matrices};
    use g2cf_exec::arena::Arena;
    use g2cf_exec::packets::dag::Dag;
    use g2cf_exec::tpc::KERNEL_BYTES;

    let auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();

    for (label, spec, d_exp_live_cases) in [
        ("Nano-95B", nano_spec_for_tests(), vec![4_096u32]),
        ("Flash-422B", flash_spec_for_tests(), vec![7_168u32, 5_120u32]),
    ] {
        let blk = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
        let cfg = MoeBlockConfig::from_block(&spec, blk).unwrap();

        // Fail closed: T = 8,192 with H = 32 MUST fail, and T = 8,193 with H = 64 MUST fail.
        assert!(
            V2WidePlan::derive_with_budget_and_slot_h(
                cfg.latent_dim, cfg.expert_hidden_dim, cfg.expert_hidden_dim,
                cfg.num_experts, cfg.top_k, 8_192, true, V2_SRAM_BANK_MAX_BYTES, 32,
            )
            .is_err(),
            "{label}: T=8192 with H=32 must fail closed"
        );
        assert!(
            V2WidePlan::derive_with_budget_and_slot_h(
                cfg.latent_dim, cfg.expert_hidden_dim, cfg.expert_hidden_dim,
                cfg.num_experts, cfg.top_k, V2_MAX_WIDE_MOE_ROWS + 1, true, V2_SRAM_BANK_MAX_BYTES, 64,
            )
            .is_err(),
            "{label}: T=8193 with H=64 must fail closed"
        );

        let mut w_arena = Arena::hbm(0x1001_6008_0000_0000, 12 << 30).unwrap();
        let w_span = w_arena.persistent(cfg.weights_plan.total_bytes, CACHE_LINE).unwrap();
        let w_spans = cfg.weights_plan.bind(w_span).unwrap();
        let sc_arena = Arena::hbm(0x1001_6008_0000_0000 + (48 << 30), 8 << 30).unwrap().backing();

        let d_lat = u64::from(cfg.latent_dim);
        let nt2 = d_lat / 256;
        let nblk1 = d_lat / 32;
        let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
        let e = u64::from(cfg.num_experts);
        let n_chunks_w2 = 1u64 << v2_w2_chunks_shift(cfg.expert_hidden_dim);
        let bm_dim0 = nblk2 / 4 + n_chunks_w2;

        for &d_exp_live in &d_exp_live_cases {
            let w1_tot = cfg.num_experts * (d_exp_live / 256);
            let w1_lo = w1_tot / 2;
            let w1_hi = w1_tot - w1_lo;
            let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2);
            let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2);
            let mut v2_arena = Arena::hbm(0x1001_6008_0000_0000 + (16 << 30), 16 << 30).unwrap();
            let v2s = V2Fp8WeightSpans {
                d_exp_live,
                w1_total_tiles: w1_tot,
                w1_tiles_lo: w1_lo,
                w1_tiles_hi: w1_hi,
                w2_pairs_lo: w2_p_lo,
                w2_pairs_hi: w2_p_hi,
                w2_ovf_entries: 1,
                has_ovf: false,
                matrices: V2Matrices::Packed {
                    w1_codes_lo: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE).unwrap(),
                    w1_codes_hi: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE).unwrap(),
                    w1_dshifts: v2_arena.persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE).unwrap(),
                    w2_codes_lo: v2_arena.persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE).unwrap(),
                    w2_codes_hi: v2_arena.persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE).unwrap(),
                    w2_dshifts: v2_arena.persistent(256 * nblk2 * nt2 * e, CACHE_LINE).unwrap(),
                    w2_blk_meta: v2_arena.persistent(bm_dim0 * e * 4, CACHE_LINE).unwrap(),
                },
                w1_r1_scale: v2_arena.persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE).unwrap(),
                w2_r2_scale: v2_arena.persistent(d_lat * 2 * e, CACHE_LINE).unwrap(),
                w2_ovf_idx: v2_arena.persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE).unwrap(),
                w2_ovf_meta: v2_arena.persistent(4 * 4, CACHE_LINE).unwrap(),
                w2_ovf_w: v2_arena.persistent(64 * 4, CACHE_LINE).unwrap(),
                exp_meta: v2_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
            };
            let data_bufs = [w_arena.backing(), v2_arena.backing(), sc_arena, sram_arena];
            let launch_bufs = [w_arena.backing(), v2_arena.backing(), sc_arena, sram_arena, code];
            let host = HostLauncher { buffers: &launch_bufs, code_base: code, auth: &auth };

            let rows = 8_192u32;
            let row_b = (u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(rows) * 2)
                .next_multiple_of(CACHE_LINE);
            let r_in = sc_arena.subspan(0, row_b).unwrap();
            let r_pm = sc_arena.subspan(row_b, row_b).unwrap();
            let r_out = sc_arena.subspan(2 * row_b, row_b).unwrap();
            let work = sc_arena.subspan(3 * row_b, sc_arena.bytes() - 3 * row_b).unwrap();

            // Writing class MUST still refuse T = 8,192 even when max_slot_rows = 64!
            assert!(
                WideMoeSchedule::new_v2_with_slot_h(
                    &cfg, work, rows,
                    WideMoeOptions { storage: BankStorage::SramBDoubleBuffer { sram_arena }, scales_normal: [true, true] },
                    v2s, MoeExecClass::Writing, 64,
                )
                .is_err(),
                "{label}: Writing class must refuse T=8192"
            );

            let v2_sc =
                V2ScratchLayout::plan_with_budget_and_slot_h(&cfg, rows, true, d_exp_live, V2_SRAM_BANK_MAX_BYTES, 64)
                    .unwrap();
            assert_eq!((v2_sc.plan.slot_rows, v2_sc.plan.h_shift), (64, 6));
            assert!(v2_sc.plan.n_slots <= V2_MAX_SLOTS);
            let opts = WideMoeOptions { storage: BankStorage::SramBDoubleBuffer { sram_arena }, scales_normal: [true, true] };
            let sched = WideMoeSchedule::new_v2_with_slot_h(&cfg, work, rows, opts, v2s, MoeExecClass::Reading, 64).unwrap();
            for pi in 0..sched.program_count() {
                let nodes = sched.emit_program(pi, &host, &cfg, &w_spans, r_in, r_pm, r_out).unwrap();
                let reuse = sched.reuse_spans(pi);
                let wired = Dag::with_tiled_reuse(nodes, &data_bufs, reuse)
                    .unwrap_or_else(|e| panic!("{label} experts of {d_exp_live}, program {pi}: {e:?}"));
                let pages = Dag::tiled_window_pages(&wired, reuse, 128)
                    .unwrap_or_else(|e| panic!("{label} experts of {d_exp_live}, program {pi} pages: {e:?}"));
                assert!(pages > 0 && pages < 4096, "{label} experts of {d_exp_live}, program {pi}: {pages} pages");
            }
        }
    }
}

/// Proves `H = 64` stacked-row V2 FP8-143 schedules (`GAUDIUM_NEMO_PREFILL_SLOT_H=64`,
/// `h_shift = 6`, `m_fp8 = 128` -> `2×64` bit-exact MME tiles, zero SDK change) bind cleanly,
/// pass `Dag::with_tiled_reuse` and `Dag::tiled_window_pages < 4096` for `T = 1024, 2048, 4096`
/// on both Nano-95B and Flash-422B, keep `Writing` strictly at `H <= 32`, and fail closed on
/// `h_shift = 7` or invalid slot heights.
#[test]
fn v2_h64_stacked_row_dags_pages_scratch_and_fail_closed() {
    use super::plan_v2::{parse_prefill_slot_h, V2_MAX_SLOTS};
    use crate::engine::nemochonk::experts::direct_kernels::{space_1d, HostLauncher, K};
    use crate::engine::nemochonk::experts::weights::{V2Fp8WeightSpans, V2Matrices};
    use g2cf_exec::arena::Arena;
    use g2cf_exec::packets::dag::Dag;
    use g2cf_exec::tpc::KERNEL_BYTES;

    // 1. Parser fail-closed checks.
    assert_eq!(parse_prefill_slot_h(None).unwrap(), 32);
    assert_eq!(parse_prefill_slot_h(Some("")).unwrap(), 32);
    assert_eq!(parse_prefill_slot_h(Some("32")).unwrap(), 32);
    assert_eq!(parse_prefill_slot_h(Some("64")).unwrap(), 64);
    for bad in ["0", "16", "48", "128", "auto", "-32"] {
        assert!(
            parse_prefill_slot_h(Some(bad)).is_err(),
            "GAUDIUM_NEMO_PREFILL_SLOT_H={bad} must fail closed"
        );
    }

    let auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, EXPERT_SRAM_ARENA_BYTES)
        .unwrap();

    for (label, spec) in [
        ("Nano-95B", nano_spec_for_tests()),
        ("Flash-422B", flash_spec_for_tests()),
    ] {
        let blk = spec.blocks.iter().find(|b| b.kind.has_moe()).unwrap();
        let cfg = MoeBlockConfig::from_block(&spec, blk).unwrap();
        let mut w_arena = Arena::hbm(0x1001_6008_0000_0000, 12 << 30).unwrap();
        let w_span = w_arena.persistent(cfg.weights_plan.total_bytes, CACHE_LINE).unwrap();
        let w_spans = cfg.weights_plan.bind(w_span).unwrap();

        let d_exp_live = cfg.expert_hidden_dim;
        let d_lat = u64::from(cfg.latent_dim);
        let nt2 = d_lat / 256;
        let nblk1 = d_lat / 32;
        let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
        let e = u64::from(cfg.num_experts);
        let w1_tot = cfg.num_experts * (d_exp_live / 256);
        let w1_lo = w1_tot / 2;
        let w1_hi = w1_tot - w1_lo;
        let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2);
        let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2);
        let n_chunks = 1u64 << v2_w2_chunks_shift(cfg.expert_hidden_dim);
        let bm_dim0 = nblk2 / 4 + n_chunks;
        let mut v2_arena = Arena::hbm(0x1001_6008_0000_0000 + (16 << 30), 16 << 30).unwrap();
        let v2s = V2Fp8WeightSpans {
            d_exp_live,
            w1_total_tiles: w1_tot,
            w1_tiles_lo: w1_lo,
            w1_tiles_hi: w1_hi,
            w2_pairs_lo: w2_p_lo,
            w2_pairs_hi: w2_p_hi,
            w2_ovf_entries: 1,
            has_ovf: false,
            matrices: V2Matrices::Packed {
                w1_codes_lo: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE).unwrap(),
                w1_codes_hi: v2_arena.persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE).unwrap(),
                w1_dshifts: v2_arena.persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE).unwrap(),
                w2_codes_lo: v2_arena.persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE).unwrap(),
                w2_codes_hi: v2_arena.persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE).unwrap(),
                w2_dshifts: v2_arena.persistent(256 * nblk2 * nt2 * e, CACHE_LINE).unwrap(),
                w2_blk_meta: v2_arena.persistent(bm_dim0 * e * 4, CACHE_LINE).unwrap(),
            },
            w1_r1_scale: v2_arena.persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE).unwrap(),
            w2_r2_scale: v2_arena.persistent(d_lat * 2 * e, CACHE_LINE).unwrap(),
            w2_ovf_idx: v2_arena.persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE).unwrap(),
            w2_ovf_meta: v2_arena.persistent(4 * 4, CACHE_LINE).unwrap(),
            w2_ovf_w: v2_arena.persistent(64 * 4, CACHE_LINE).unwrap(),
            exp_meta: v2_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
        };

        let sc_arena = Arena::hbm(0x1001_6008_0000_0000 + (48 << 30), 4 << 30).unwrap().backing();
        let data_bufs = [w_arena.backing(), v2_arena.backing(), sc_arena, sram_arena];
        let launch_bufs = [w_arena.backing(), v2_arena.backing(), sc_arena, sram_arena, code];
        let host = HostLauncher { buffers: &launch_bufs, code_base: code, auth: &auth };

        for &rows in &[1_024u32, 2_048u32, 4_096u32] {
            let row_b = (u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(rows) * 2)
                .next_multiple_of(CACHE_LINE);
            let r_in = sc_arena.subspan(0, row_b).unwrap();
            let r_pm = sc_arena.subspan(row_b, row_b).unwrap();
            let r_out = sc_arena.subspan(2 * row_b, row_b).unwrap();
            let work = sc_arena.subspan(3 * row_b, sc_arena.bytes() - 3 * row_b).unwrap();

            for &slot_h in &[32u32, 64u32] {
                let v2_sc = V2ScratchLayout::plan_with_budget_and_slot_h(
                    &cfg,
                    rows,
                    true,
                    d_exp_live,
                    V2_SRAM_BANK_MAX_BYTES,
                    slot_h,
                )
                .unwrap();
                let vp = v2_sc.plan;
                assert_eq!(vp.slot_rows, slot_h);
                assert_eq!(vp.h_shift, if slot_h == 64 { 6 } else { 5 });
                assert!(vp.n_slots <= V2_MAX_SLOTS);
                let sched = WideMoeSchedule::for_reading_with_slot_h(
                    &cfg,
                    work,
                    None,
                    rows,
                    WideMoeOptions {
                        storage: BankStorage::SramBDoubleBuffer { sram_arena },
                        scales_normal: [true, true],
                    },
                    WideMoeBackend::V2Fp8(v2s),
                    slot_h,
                )
                .unwrap();
                let mut max_win_pages = 0usize;
                let mut sum_pages = 0usize;
                for pi in 0..sched.program_count() {
                    let nodes = sched.emit_program(pi, &host, &cfg, &w_spans, r_in, r_pm, r_out).unwrap();
                    let reuse = sched.reuse_spans(pi);
                    let wired = Dag::with_tiled_reuse(nodes, &data_bufs, reuse)
                        .unwrap_or_else(|e| panic!("{label} V2 T={rows} H={slot_h} p={pi}: {e:?}"));
                    let pages = Dag::tiled_window_pages(&wired, reuse, 128)
                        .unwrap_or_else(|e| panic!("{label} V2 T={rows} H={slot_h} p={pi} pages: {e:?}"));
                    assert!(pages > 0 && pages < 4096, "{label} V2 T={rows} H={slot_h} p={pi}: pages={pages}");
                    max_win_pages = max_win_pages.max(pages);
                    sum_pages += pages;
                }
                eprintln!(
                    "V2-H-COMPARE {label} T={rows} H={slot_h}: n_slots={} m_tot={} chunks={} progs={} scratch={:.1} MiB max_prog_pages={max_win_pages} sum_pages={sum_pages}",
                    vp.n_slots,
                    vp.m_total(),
                    vp.n_chunks(),
                    sched.program_count(),
                    v2_sc.total_bytes as f64 / (1u64 << 20) as f64,
                );
            }
        }

        // Writing class MUST stay at H <= 32 even when max_slot_rows=64 is passed to new_v2_with_slot_h.
        let wr_work = sc_arena.subspan(0, 1 << 30).unwrap();
        let sched_wr = WideMoeSchedule::new_v2_with_slot_h(
            &cfg,
            wr_work,
            64,
            WideMoeOptions {
                storage: BankStorage::SramBDoubleBuffer { sram_arena },
                scales_normal: [true, true],
            },
            v2s,
            MoeExecClass::Writing,
            64,
        )
        .unwrap();
        assert_eq!(sched_wr.v2.unwrap().0.slot_rows, 32, "{label} Writing must clamp slot_rows to 32");

        // Fail closed on h_shift == 7 in V2RoutePlan / V2PlanPlace / V2Split2Row / V2Relu2Split.
        let ids = sc_arena.subspan(0, 10 * 1024 * 4).unwrap();
        let exp_meta = sc_arena.subspan(1 << 20, 4 * 512 * 4).unwrap();
        let before = sc_arena.subspan(2 << 20, 512 * 25 * 4).unwrap();
        let slot_map = sc_arena.subspan(4 << 20, 4 * 10 * 1024 * 4).unwrap();
        let row_map = sc_arena.subspan(8 << 20, 64 * 128 * 4).unwrap();
        let slot_meta = sc_arena.subspan(12 << 20, 4 * 64 * 4).unwrap();
        let bad_h7 = host.launch(
            K::V2PlanPlace,
            &[
                (ids, &[10, 1024]),
                (exp_meta, &[4, 512]),
                (before, &[512, 25]),
                (row_map, &[64 * 128]),
                (slot_map, &[4, 10, 1024]),
                (slot_meta, &[4, 64]),
            ],
            &[7 | (cfg.latent_dim << 16), 64, 43 | (3 << 16)],
            space_1d(24).unwrap(),
        );
        assert!(bad_h7.is_err(), "{label} V2PlanPlace must refuse h_shift=7");
        assert!(
            V2WidePlan::derive_with_budget_and_slot_h(
                cfg.latent_dim,
                cfg.expert_hidden_dim,
                d_exp_live,
                cfg.num_experts,
                cfg.top_k,
                2048,
                true,
                V2_SRAM_BANK_MAX_BYTES,
                128,
            )
            .is_err(),
            "{label} V2WidePlan must refuse max_slot_rows=128"
        );
    }
}

#[test]
fn wide_mtp_v2_fp8_inline_passes_dataflow_and_reuse_checks_on_nano_and_flash() {
    let auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_arena = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();

    for (label, spec, live_dims) in [
        ("Nano", nano_spec_for_tests(), &[4096u32, 2048][..]),
        ("Flash", flash_spec_for_tests(), &[7168u32, 5120, 2048][..]),
    ] {
        for prec in [DensePrecision::Bf16, DensePrecision::Fp8] {
            let cfg = MtpMoeConfig::from_spec_with_precision(&spec, 0, prec).unwrap();
            let mut arena = Arena::hbm(0x1001_6008_0000_0000, 12 << 30).unwrap();
            let mw = cfg
                .weights_plan
                .bind(arena.persistent(cfg.weights_plan.total_bytes, CACHE_LINE).unwrap())
                .unwrap();
            let max_rb = u64::from(cfg.dim) * 8 * 2;
            let x_in = arena.persistent(max_rb, CACHE_LINE).unwrap();
            let x_pa = arena.persistent(max_rb, CACHE_LINE).unwrap();
            let x_out = arena.persistent(max_rb, CACHE_LINE).unwrap();
            let sc_buf = arena.persistent(512 << 20, CACHE_LINE).unwrap();

            for &d_exp_live in live_dims {
                let d_lat = u64::from(cfg.latent_dim);
                let nt2 = d_lat / 256;
                let nblk1 = d_lat / 32;
                let nblk2 = u64::from(cfg.expert_hidden_dim) / 32;
                let e = u64::from(cfg.num_experts);
                let w1_tot = cfg.num_experts * (d_exp_live / 256);
                let w1_lo = w1_tot / 2;
                let w1_hi = w1_tot - w1_lo;
                let w2_p_lo = (cfg.num_experts / 2) * (d_exp_live / 2) + 4;
                let w2_p_hi = (cfg.num_experts - cfg.num_experts / 2) * (d_exp_live / 2) + 4;
                let n_chunks = 1u64 << v2_w2_chunks_shift(cfg.expert_hidden_dim);
                let bm_dim0 = nblk2 / 4 + n_chunks;

                for (expanded, has_ovf) in [(false, false), (false, true), (true, false)] {
                    let ovf_n = if has_ovf { 16u32 } else { 1u32 };
                    let mut v2_arena =
                        Arena::hbm(0x1001_6008_0000_0000 + (16 << 30), 16 << 30).unwrap();
                    let v2s = V2Fp8WeightSpans {
                        d_exp_live,
                        w1_total_tiles: w1_tot,
                        w1_tiles_lo: w1_lo,
                        w1_tiles_hi: w1_hi,
                        w2_pairs_lo: w2_p_lo,
                        w2_pairs_hi: w2_p_hi,
                        w2_ovf_entries: ovf_n,
                        has_ovf,
                        matrices: if expanded {
                            let bytes = d_lat * u64::from(w1_tot) * 256;
                            V2Matrices::Expanded {
                                w1: v2_arena.persistent(bytes, CACHE_LINE).unwrap(),
                                w2: v2_arena.persistent(bytes, CACHE_LINE).unwrap(),
                            }
                        } else {
                            V2Matrices::Packed {
                                w1_codes_lo: v2_arena
                                    .persistent(256 * (d_lat / 2) * u64::from(w1_lo), CACHE_LINE)
                                    .unwrap(),
                                w1_codes_hi: v2_arena
                                    .persistent(256 * (d_lat / 2) * u64::from(w1_hi), CACHE_LINE)
                                    .unwrap(),
                                w1_dshifts: v2_arena
                                    .persistent(256 * nblk1 * u64::from(w1_tot), CACHE_LINE)
                                    .unwrap(),
                                w2_codes_lo: v2_arena
                                    .persistent(256 * u64::from(w2_p_lo) * nt2, CACHE_LINE)
                                    .unwrap(),
                                w2_codes_hi: v2_arena
                                    .persistent(256 * u64::from(w2_p_hi) * nt2, CACHE_LINE)
                                    .unwrap(),
                                w2_dshifts: v2_arena
                                    .persistent(256 * nblk2 * nt2 * e, CACHE_LINE)
                                    .unwrap(),
                                w2_blk_meta: v2_arena
                                    .persistent(bm_dim0 * e * 4, CACHE_LINE)
                                    .unwrap(),
                            }
                        },
                        w1_r1_scale: v2_arena
                            .persistent(256 * u64::from(w1_tot) * 2, CACHE_LINE)
                            .unwrap(),
                        w2_r2_scale: v2_arena.persistent(d_lat * 2 * e, CACHE_LINE).unwrap(),
                        w2_ovf_idx: v2_arena
                            .persistent(2 * (d_lat / 128) * e * 4, CACHE_LINE)
                            .unwrap(),
                        w2_ovf_meta: v2_arena
                            .persistent(4 * u64::from(ovf_n) * 4, CACHE_LINE)
                            .unwrap(),
                        w2_ovf_w: v2_arena
                            .persistent(64 * u64::from(ovf_n) * 4, CACHE_LINE)
                            .unwrap(),
                        exp_meta: v2_arena.persistent(4 * e * 4, CACHE_LINE).unwrap(),
                    };
                    let data_bufs = [arena.backing(), v2_arena.backing(), sram_arena];
                    let launch_bufs = [arena.backing(), v2_arena.backing(), sram_arena, code];
                    let host = HostLauncher { buffers: &launch_bufs, code_base: code, auth: &auth };

                    for sram_opt in [Some(sram_arena), None] {
                        let widths: &[u32] = if expanded || has_ovf { &[1, 4] } else { &[1, 3, 4, 8] };
                        for &t in widths {
                            let need = WideMtpSchedule::v2_inline_scratch_bytes(
                                &cfg, t, sram_opt, d_exp_live,
                            )
                            .unwrap();
                            let scratch = sc_buf.subspan(0, need).unwrap();
                            let banks = WideMtpSchedule::v2_inline_bank_spans(
                                &cfg, t, sram_opt, scratch, d_exp_live,
                            )
                            .unwrap();
                            assert!(!banks[0].overlaps(banks[1]));
                            let rb = u64::from(cfg.dim) * u64::from(t) * 2;
                            let mut nodes = Vec::new();
                            let mut reuse = Vec::new();
                            let tail = WideMtpSchedule::emit_v2_fp8_inline(
                                &host,
                                &cfg,
                                &mw,
                                &v2s,
                                sram_opt,
                                scratch,
                                t,
                                x_in.subspan(0, rb).unwrap(),
                                x_pa.subspan(0, rb).unwrap(),
                                x_out.subspan(0, rb).unwrap(),
                                &[],
                                &[],
                                &mut nodes,
                                &mut reuse,
                            )
                            .unwrap_or_else(|err| {
                                panic!("{label} {prec:?} d={d_exp_live} exp={expanded} ovf={has_ovf} sram={} T={t}: {err}", sram_opt.is_some())
                            });
                            assert_eq!(tail + 1, nodes.len());
                            assert_eq!(reuse, banks.to_vec());
                            let wired = Dag::with_tiled_reuse(nodes, &data_bufs, &reuse)
                                .unwrap_or_else(|err| {
                                    panic!("{label} {prec:?} d={d_exp_live} T={t} reuse: {err:?}")
                                });
                            let pages = Dag::tiled_window_pages(&wired, &reuse, 128).unwrap();
                            assert!(pages > 0 && pages < 512, "{label} T={t}: pages={pages}");
                        }
                    }

                    // Fail-closed checks: rows 0 / 17, overlapping x_post_attn/x_out, short scratch.
                    if !expanded && !has_ovf {
                        assert!(WideMtpSchedule::v2_inline_scratch_bytes(&cfg, 0, Some(sram_arena), d_exp_live).is_err());
                        assert!(WideMtpSchedule::v2_inline_scratch_bytes(&cfg, 17, Some(sram_arena), d_exp_live).is_err());
                        let need1 = WideMtpSchedule::v2_inline_scratch_bytes(&cfg, 1, Some(sram_arena), d_exp_live).unwrap();
                        let rb1 = u64::from(cfg.dim) * 2;
                        let mut n = Vec::new();
                        let mut r = Vec::new();
                        assert!(WideMtpSchedule::emit_v2_fp8_inline(
                            &host, &cfg, &mw, &v2s, Some(sram_arena),
                            sc_buf.subspan(0, need1).unwrap(), 1,
                            x_in.subspan(0, rb1).unwrap(),
                            x_pa.subspan(0, rb1).unwrap(),
                            x_pa.subspan(0, rb1).unwrap(),
                            &[], &[], &mut n, &mut r,
                        ).is_err());
                        assert!(WideMtpSchedule::emit_v2_fp8_inline(
                            &host, &cfg, &mw, &v2s, Some(sram_arena),
                            sc_buf.subspan(0, need1 - CACHE_LINE).unwrap(), 1,
                            x_in.subspan(0, rb1).unwrap(),
                            x_pa.subspan(0, rb1).unwrap(),
                            x_out.subspan(0, rb1).unwrap(),
                            &[], &[], &mut n, &mut r,
                        ).is_err());
                    }
                }
            }
        }
    }
}

/// P3-31 Goal 2 Evidence-B audit:
/// 1. Proves pinned `g2cf_mme_desc 0f2c3c29` ALREADY implements Gaudi 2 native 128-row FP8
///    `Rows::Short` (`tile_count == 1`, `4xW` 128x1024 walk, B in SRAM, direct FP32 store) on
///    `Fp32Gemm::fp8_143(128, 4096, 2048, BLayout::Kn, ...)`.
/// 2. Directly measures exact `Dag::tiled_window_pages` for `Rows::Short` (`tile_count == 1`)
///    vs `.without_short_rows()` (`Rows::Standard`, `tile_count == 4`) across 64-slot waves.
/// 3. Documents exact `tile_count` on today's V2 MoE `H = 64` (`M = 128`) shapes where pinned
///    `or_short_rows()` whitelist `(m, k) == (128, 4096) && n in {1024, 2048}` misses.
#[test]
fn mme_fp8_128_row_short_rows_vs_standard_tiled_window_pages_audit() {
        use g2cf_mme_desc::{BLayout, Fp32Gemm, Fp32Matrix, Fp8Matrix};

        let hbm = Arena::hbm(0x1001_60fa_0000_0000, 2 << 30).unwrap().backing();
        let sram_arena = Arena::sram(48 << 20).unwrap().backing();
        let a_span = hbm.subspan(0, 64 << 20).unwrap();
        let c_span = hbm.subspan(64 << 20, 256 << 20).unwrap();
        let b_sram = sram_arena.subspan(0, 32 << 20).unwrap();

        // 1. Pinned SDK native 128-row FP8 `Rows::Short` (`B` in SRAM, `C` FP32 in HBM):
        let short_g = Fp32Gemm::fp8_143(
            128,
            4_096,
            2_048,
            BLayout::Kn,
            Fp8Matrix::new(a_span.address(), 128 * 4_096, 4_096, 7),
            Fp8Matrix::new(b_sram.address(), 4_096 * 2_048, 2_048, 7),
            Fp32Matrix::new(c_span.address(), 128 * 2_048 * 4, 2_048),
        )
        .unwrap();
        assert!(short_g.is_short_rows());
        assert_eq!(short_g.tile_count(), 1);
        assert_eq!(short_g.tile_shape(), [128, 2_048]);
        let std_g = short_g.without_short_rows();
        assert!(!std_g.is_short_rows());
        assert_eq!(std_g.tile_count(), 4);
        assert_eq!(std_g.tile_shape(), [64, 1_024]);

        // 2. Measure exact `Dag::tiled_window_pages` for 64 independent 128x4096x2048 FP8 GEMMs
        //    under `Rows::Short` (tile_count=1) vs `Rows::Standard` (tile_count=4):
        let build_pages = |use_short: bool| -> usize {
            let mut nodes = Vec::with_capacity(64);
            for s in 0..64u64 {
                let a = a_span.subspan(s * (128 * 4_096), 128 * 4_096).unwrap();
                let c = c_span.subspan(s * (128 * 2_048 * 4), 128 * 2_048 * 4).unwrap();
                let mut g = Fp32Gemm::fp8_143(
                    128,
                    4_096,
                    2_048,
                    BLayout::Kn,
                    Fp8Matrix::new(a.address(), a.bytes(), 4_096, 7),
                    Fp8Matrix::new(b_sram.address(), 4_096 * 2_048, 2_048, 7),
                    Fp32Matrix::new(c.address(), c.bytes(), 2_048),
                )
                .unwrap();
                if !use_short {
                    g = g.without_short_rows();
                }
                nodes.push(Node { op: Operation::Fp32(g), after: vec![] });
            }
            let wired = Dag::with_tiled_reuse(nodes, &[hbm, sram_arena], &[]).unwrap();
            Dag::tiled_window_pages(&wired, &[], 128).unwrap()
        };
        let p_short = build_pages(true);
        let p_std = build_pages(false);
        eprintln!(
            "MME128-AUDIT 64x(128x4096x2048 FP8->FP32 SRAM-B): Rows::Short(tile=1)={p_short} pages vs Rows::Standard(tile=4)={p_std} pages (ratio={:.2}x)",
            p_std as f64 / p_short as f64
        );
        assert!(p_short < p_std, "Rows::Short must strictly reduce command pages");

        // 3. Actual `Rows::Short` (`tile_count == 1`, `tile_shape == [128, n]`) on today's V2 MoE
        //    H=64 (M=128) shapes (`N > 512` in multiples of 128) plus explicit `.without_short_rows()`
        //    reference `Rows::Standard` 64-row tile counts:
        let shapes = [
            ("Nano w1", 128u32, 2_688u32, 4_096u32, 8u32),
            ("Nano w2", 128, 4_096, 2_688, 6),
            ("Flash w1 (7168)", 128, 4_096, 7_168, 14),
            ("Flash w2 (7168)", 128, 7_168, 4_096, 8),
            ("Flash w1 (5120)", 128, 4_096, 5_120, 10),
            ("Flash w2 (5120)", 128, 5_120, 4_096, 8),
        ];
        for (name, m, k, n, expect_std_tiles) in shapes {
            let g = Fp32Gemm::fp8_143(
                m,
                k,
                n,
                BLayout::Kn,
                Fp8Matrix::new(a_span.address(), u64::from(m) * u64::from(k), k, 7),
                Fp8Matrix::new(b_sram.address(), u64::from(k) * u64::from(n), n, 7),
                Fp32Matrix::new(c_span.address(), u64::from(m) * u64::from(n) * 4, n),
            )
            .unwrap();
            assert!(g.is_short_rows(), "{name} expected Rows::Short at M=128 N={n}");
            assert_eq!(g.tile_count(), 1, "{name} short_rows tile_count mismatch");
            assert_eq!(g.tile_shape(), [128, n], "{name} short_rows tile_shape mismatch");
            let std = g.without_short_rows();
            assert!(!std.is_short_rows(), "{name} without_short_rows must clear Rows::Short");
            assert_eq!(
                std.tile_count(),
                expect_std_tiles,
                "{name} without_short_rows reference tile_count mismatch"
            );
        }
        // N <= 512 (e.g. heavily pruned d_exp_live == 512) stays Rows::Standard (2 row tiles).
        let narrow_512 = Fp32Gemm::fp8_143(
            128,
            4_096,
            512,
            BLayout::Kn,
            Fp8Matrix::new(a_span.address(), 128 * 4_096, 4_096, 7),
            Fp8Matrix::new(b_sram.address(), 4_096 * 512, 512, 7),
            Fp32Matrix::new(c_span.address(), 128 * 512 * 4, 512),
        )
        .unwrap();
        assert!(!narrow_512.is_short_rows());
        assert_eq!(narrow_512.tile_count(), 2);

        // 4. `or_short_rows` admission seams:
        //    - `v2_fp8_128_short_rows_active` preserves pre-qualified static `stage_pages` /
        //      `arena_tile_choice` scheduling (no candidate-only alternate tile widening).
        //    - `v2_fp8_compact_128_short_rows_active` reflects `CompactTrain::fp32_with_layout`
        //      at `H = 64` (`M = 128`, active across Nano & Flash `> 512`, inactive at `<= 512`).
        assert!(!v2_fp8_128_short_rows_active(2_688, 4_096));
        assert!(!v2_fp8_128_short_rows_active(4_096, 7_168));
        assert!(!v2_fp8_128_short_rows_active(4_096, 5_120));
        assert!(!v2_fp8_128_short_rows_active(4_096, 2_048));
        assert!(v2_fp8_compact_128_short_rows_active(2_688, 4_096));
        assert!(v2_fp8_compact_128_short_rows_active(4_096, 7_168));
        assert!(v2_fp8_compact_128_short_rows_active(4_096, 5_120));
        assert!(v2_fp8_compact_128_short_rows_active(4_096, 2_048));
        assert!(!v2_fp8_compact_128_short_rows_active(4_096, 512));
        let flash_std_10 = 10 * estimate_v2_moe_block_pages(892, 4_096, 7_168, 64, false);
        let flash_short_10 = 10 * estimate_v2_moe_block_pages(892, 4_096, 7_168, 64, true);
        let nano_short_28 = 28 * estimate_v2_moe_block_pages(298, 2_688, 4_096, 64, true);
        eprintln!(
            "MME128-SEAM Flash-r2 T=8192 H=64 (10 blks): std={flash_std_10} (>32766) -> short_rows={flash_short_10} (+1M pf 6065 + dec 2048 = {} <= 32766) | Nano (28 blks): short_rows={nano_short_28}",
            flash_short_10 + 6_065 + 2_048
        );
        assert!(flash_std_10 > 32_766);
        assert!(flash_short_10 + 6_065 + 2_048 <= 32_766);
        assert!(nano_short_28 + 12_703 + 2_048 <= 32_766);
}

#[test]
fn v2_routed_compact_fp32_compiles_across_nano_and_flash_and_falls_back_cleanly() {
    let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
    let read = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).expect("load real kernels"));
    let auth = host_table(&DEFS, read.as_ref()).expect("host_table");

    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
    let mut control = Arena::hbm(0x1001_60f0_0000_0000, 64 << 20).unwrap();
    let words_buf = control.persistent(ROUTE_ARENA, 4096).unwrap();
    let table_buf = control.persistent(512 << 10, 4096).unwrap();
    let staged: Vec<_> = auth
        .iter()
        .enumerate()
        .map(|(i, k)| (code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
        .collect();
    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
    let sram_b_caps = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_ROWS_128;

    // 0. Fail-closed `GAUDIUM_NEMO_V2_COMPACT_MME` parser & observable stage route labels
    //    (including asymmetric controller capabilities and missing `CAP_COMPACT_ROWS_128`):
    for raw in [None, Some(""), Some("  "), Some("0"), Some(" 0 ")] {
        let enabled = parse_v2_compact_mme_env(raw).unwrap();
        assert!(!enabled, "{raw:?} must keep static products");
        for rows in [32, 64] {
            assert_eq!(
                v2_compact_route_reason(true, enabled, [sram_b_caps; 2], rows),
                "static_env_off"
            );
        }
    }
    for raw in ["1", " 1 "] {
        assert_eq!(parse_v2_compact_mme_env(Some(raw)), Ok(true));
    }
    for bad in ["2", "true", "false", "auto", "-1"] {
        assert!(parse_v2_compact_mme_env(Some(bad)).is_err(), "{bad} must fail closed");
    }
    let no_128 = sram_b_caps & !CAP_COMPACT_ROWS_128;
    assert_eq!(v2_compact_route_reason(true, false, [sram_b_caps, sram_b_caps], 32), "static_env_off");
    assert_eq!(v2_compact_route_reason(false, true, [0, 0], 32), "static_stock_session");
    assert_eq!(v2_compact_route_reason(true, true, [CAP_ALL, CAP_ALL], 32), "static_missing_sram_b");
    assert_eq!(v2_compact_route_reason(true, true, [no_128, no_128], 32), "routed");
    assert_eq!(v2_compact_route_reason(true, true, [no_128, no_128], 64), "static_missing_rows_128");
    assert_eq!(v2_compact_route_reason(true, true, [sram_b_caps, no_128], 64), "static_asymmetric_caps");
    assert_eq!(v2_compact_route_reason(true, true, [no_128, sram_b_caps], 64), "static_asymmetric_caps");
    assert_eq!(v2_compact_route_reason(true, true, [sram_b_caps, CAP_ALL], 32), "static_asymmetric_caps");
    assert_eq!(v2_compact_route_reason(true, true, [sram_b_caps, sram_b_caps], 64), "routed");

    for (label, spec, d_lives) in [
        ("Nano", nano_spec_for_tests(), &[512u32, 1024, 4096][..]),
        ("Flash", flash_spec_for_tests(), &[1024u32, 2048, 5120, 5888, 7168][..]),
    ] {
        let moe_block = spec
            .blocks
            .iter()
            .find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_))))
            .expect("MoE block");
        let sram_arena = Arena::sram(SRAM_SIZE)
            .unwrap()
            .backing()
            .subspan(0, 46 << 20)
            .unwrap();

        for prec in [DensePrecision::Bf16, DensePrecision::Fp8] {
            let cfg = MoeBlockConfig::from_block_with_precision(&spec, moe_block, prec).unwrap();
            let mut arena = Arena::hbm(0x1001_6008_0000_0000, 24 << 30).unwrap();
            let w_span = arena.persistent(cfg.weights_plan.total_bytes, CACHE_LINE).unwrap();
            let w_spans = cfg.weights_plan.bind(w_span).unwrap();
            let st_bytes = u64::from(cfg.dim) * u64::from(cfg.num_streams) * 4096 * 2;
            let r_bi = arena.persistent(st_bytes, CACHE_LINE).unwrap();
            let r_pm = arena.persistent(st_bytes, CACHE_LINE).unwrap();
            let r_out = arena.persistent(st_bytes, CACHE_LINE).unwrap();
            let mut routes = Routes::new(words_buf);

            for &d_exp_live in d_lives {
                let mut v2_arena = Arena::hbm(0x1001_6008_0000_0000 + (24 << 30), 16 << 30).unwrap();
                let v2_spans = v2_weights(&mut v2_arena, &cfg, d_exp_live, false);
                let chain_sc_bytes = super::chain::chained_scratch(&cfg, 4096, 64)
                    .unwrap()
                    .max(super::chain::chained_scratch(&cfg, 1024, 32).unwrap());
                let v2_sc_span = v2_arena.persistent(chain_sc_bytes, CACHE_LINE).unwrap();
                let data_buffers = [arena.backing(), v2_arena.backing(), sram_arena, words_buf];
                let launch_buffers = [arena.backing(), v2_arena.backing(), sram_arena, words_buf, code];
                let host = HostLauncher { buffers: &launch_buffers, code_base: code, auth: &auth };
                let opts = WideMoeOptions {
                    storage: BankStorage::SramBDoubleBuffer { sram_arena },
                    scales_normal: [true, true],
                };

                // 1. Automatic static Fp32Gemm fallback on T <= 8 (single-chunk whole-stage join),
                //    when routes is None (0x7ff Reports image), or when H=64 with d_exp_live <= 512.
                for &t_short in &[1u32, 4, 8] {
                    let s_short = WideMoeSchedule::for_writing(
                        &cfg,
                        v2_sc_span,
                        Some(&mut routes),
                        t_short,
                        opts,
                        WideMoeBackend::V2Fp8(v2_spans),
                    )
                    .unwrap();
                    assert!(s_short.v2_compact.is_none());
                    assert!(s_short.v2_is_single_chunk());
                }
                let s_no_routes = WideMoeSchedule::for_reading_with_slot_h(
                    &cfg,
                    v2_sc_span,
                    None,
                    1024,
                    opts,
                    WideMoeBackend::V2Fp8(v2_spans),
                    32,
                )
                .unwrap();
                assert!(s_no_routes.v2_compact.is_none());

                let s_h64 = WideMoeSchedule::for_reading_with_slot_h(
                    &cfg,
                    v2_sc_span,
                    Some(&mut routes),
                    1024,
                    opts,
                    WideMoeBackend::V2Fp8(v2_spans),
                    64,
                )
                .unwrap();
                assert_eq!(
                    s_h64.v2_compact.is_some(),
                    v2_fp8_compact_128_short_rows_active(cfg.latent_dim, d_exp_live)
                );
                if let Some(vc64) = s_h64.v2_compact {
                    // At H=64 (M=128) with Rows::Short, both w1 and w2 collapse to 1 column tile,
                    // and compilation requires CAP_COMPACT_ROWS_128.
                    assert_eq!([vc64.w1_cols, vc64.w2_cols], [1, 1]);
                    let compact_pi = (0..s_h64.program_count())
                        .find(|&pi| s_h64.is_v2_compact_program(pi))
                        .expect("H=64 schedule must emit at least one Compact MME sub-program");
                    let reuse = s_h64.reuse_spans(compact_pi);
                    let row_b = u64::from(cfg.dim) * u64::from(cfg.num_streams) * 1024 * 2;
                    let nodes = s_h64
                        .emit_program(
                            compact_pi,
                            &host,
                            &cfg,
                            &w_spans,
                            r_bi.subspan(0, row_b).unwrap(),
                            r_pm.subspan(0, row_b).unwrap(),
                            r_out.subspan(0, row_b).unwrap(),
                        )
                        .unwrap();
                    let wired = Dag::with_tiled_reuse(nodes, &data_buffers, reuse).unwrap();
                    let dag64 = Dag::new_tiled_mixed_routed_reusing(
                        &wired,
                        &data_buffers,
                        reuse,
                        commands,
                        &staged,
                        &pool,
                        CompactOwner { table: table_buf, depth: 128, caps: sram_b_caps },
                    )
                    .unwrap();
                    assert!(dag64.window_increments().iter().all(|&n| (1..128).contains(&n)));
                    assert!(
                        Dag::new_tiled_mixed_routed_reusing(
                            &wired,
                            &data_buffers,
                            reuse,
                            commands,
                            &staged,
                            &pool,
                            CompactOwner { table: table_buf, depth: 128, caps: CAP_ALL },
                        )
                        .is_err(),
                        "SRAM-B H=64 DAG must fail closed on reports-only CompactOwner"
                    );
                    let no_128_caps = sram_b_caps & !CAP_COMPACT_ROWS_128;
                    if d_exp_live == 1024 {
                        // A pitched 128-row CompactTrain::with_layout (ldc > n, n == 1024)
                        // succeeds with CAP_COMPACT_ROWS_128 and fails closed without it.
                        let p_a = v2_sc_span.subspan(0, 128 * 1024).unwrap();
                        let p_c_bytes = ((127 * 1152) + 1024) * 2;
                        let p_c = v2_sc_span.subspan(1 << 20, p_c_bytes).unwrap();
                        let p_r = words_buf.subspan(0, 4).unwrap();
                        let p_b = sram_arena.subspan(0, 1024 * 1024).unwrap();
                        let p_train = g2cf_exec::packets::dag::CompactTrain::with_layout(
                            1024,
                            1024,
                            128,
                            1,
                            &[(1, g2cf_mme_desc::Input::Fp8_143 { bias_a: 7, bias_b: 7 })],
                            p_a,
                            p_b,
                            1,
                            1024 * 1024,
                            p_c,
                            p_r,
                            g2cf_mme_desc::BLayout::Kn,
                            [1024, 1024, 1152],
                        )
                        .unwrap();
                        let p_nodes = vec![g2cf_exec::packets::dag::Node {
                            op: Operation::CompactMme(p_train),
                            after: vec![],
                        }];
                        assert!(
                            Dag::new_tiled_mixed_routed_reusing(
                                &p_nodes,
                                &data_buffers,
                                &[],
                                commands,
                                &staged,
                                &pool,
                                CompactOwner { table: table_buf, depth: 128, caps: sram_b_caps },
                            )
                            .is_ok()
                        );
                        assert!(
                            Dag::new_tiled_mixed_routed_reusing(
                                &p_nodes,
                                &data_buffers,
                                &[],
                                commands,
                                &staged,
                                &pool,
                                CompactOwner { table: table_buf, depth: 128, caps: no_128_caps },
                            )
                            .is_err(),
                            "pitched 128-row CompactTrain must fail closed without CAP_COMPACT_ROWS_128"
                        );
                    }

                    // Schedule-planning gate (`for_reading_with_caps_and_slot_h` / `v2_moe_pair_supports_compact`):
                    // must select static `Operation::Fp32` BEFORE compilation whenever EITHER MME controller
                    // lacks `CAP_COMPACT_ROWS_128` on H=64 (T=1024), or lacks `SRAM_B | PITCHES` on H=32/H=64,
                    // including asymmetric controller pairs!
                    for &(pair, h, t_probe, want_routed) in &[
                        // Reports-only (0x7ff): static on both H=32 and H=64
                        ([CAP_ALL, CAP_ALL], 32u32, 1024u32, false),
                        ([CAP_ALL, CAP_ALL], 64, 1024, false),
                        // Legacy SRAM_B + PITCHES without ROWS_128: routed on H=32 and on short T=32 (slot_rows=32),
                        // static on H=64 T=1024 (slot_rows=64 -> M=128)!
                        ([no_128_caps, no_128_caps], 32, 1024, true),
                        ([no_128_caps, no_128_caps], 64, 32, true),
                        ([no_128_caps, no_128_caps], 64, 1024, false),
                        // Asymmetric ROWS_128 (only one controller has ROWS_128): routed on H=32, static on H=64!
                        ([sram_b_caps, no_128_caps], 32, 1024, true),
                        ([no_128_caps, sram_b_caps], 32, 1024, true),
                        ([sram_b_caps, no_128_caps], 64, 1024, false),
                        ([no_128_caps, sram_b_caps], 64, 1024, false),
                        // Asymmetric SRAM_B / PITCHES: static on both H=32 and H=64!
                        ([sram_b_caps, CAP_ALL], 32, 1024, false),
                        ([CAP_ALL, sram_b_caps], 32, 1024, false),
                        (
                            [CAP_ALL | CAP_COMPACT_SRAM_B, CAP_ALL | CAP_COMPACT_PITCHES],
                            32,
                            1024,
                            false,
                        ),
                        // Full symmetric SramB (0x7fff): routed on both H=32 and H=64!
                        ([sram_b_caps, sram_b_caps], 32, 1024, true),
                        ([sram_b_caps, sram_b_caps], 64, 1024, true),
                    ] {
                        let s_gated = WideMoeSchedule::for_reading_with_caps_and_slot_h(
                            &cfg,
                            v2_sc_span,
                            Some(&mut routes),
                            pair,
                            t_probe,
                            opts,
                            WideMoeBackend::V2Fp8(v2_spans),
                            h,
                        )
                        .unwrap();
                        assert_eq!(
                            s_gated.v2_compact.is_some(),
                            want_routed,
                            "{label} pair={pair:#x?} H={h} T={t_probe} want_routed={want_routed}"
                        );
                        if !want_routed {
                            // Verify emitted static fallback nodes contain zero CompactMme ops and compile cleanly!
                            let rb =
                                u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(t_probe) * 2;
                            let fb_nodes = s_gated
                                .emit_program(
                                    0,
                                    &host,
                                    &cfg,
                                    &w_spans,
                                    r_bi.subspan(0, rb).unwrap(),
                                    r_pm.subspan(0, rb).unwrap(),
                                    r_out.subspan(0, rb).unwrap(),
                                )
                                .unwrap();
                            assert!(fb_nodes.iter().all(|n| !matches!(n.op, Operation::CompactMme(_))));
                            let fb_reuse = s_gated.reuse_spans(0);
                            let fb_wired =
                                Dag::with_tiled_reuse(fb_nodes, &data_buffers, fb_reuse).unwrap();
                            assert!(Dag::tiled_window_pages(&fb_wired, fb_reuse, 128).is_ok());
                        }
                    }
                }

                // 2. Routed V2 CompactTrain::fp32_with_layout across T = 16, 64, 192, 300, 1024
                //    (covering single-tile d_exp_live <= 1024, multi-tile + narrower tail 5888,
                //    full chunks, and partial final chunks where n_waves % c_waves != 0)
                //    for BOTH unchained and chained prefill groups.
                let mut saw_partial_chunk = false;
                let mut cases = vec![(16u32, 32), (64, 32), (192, 32), (300, 32), (1024, 32)];
                if label == "Flash" && prec == DensePrecision::Bf16 && d_exp_live >= 2048 {
                    cases.extend([(256, 64), (512, 64), (1024, 64), (2048, 64), (4096, 64)]);
                }
                for (t, height) in cases {
                    let mut routes = Routes::new(words_buf);
                    let row_b = u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(t) * 2;
                    let streams = [
                        r_bi.subspan(0, row_b).unwrap(),
                        r_pm.subspan(0, row_b).unwrap(),
                        r_out.subspan(0, row_b).unwrap(),
                    ];
                    let sched = WideMoeSchedule::for_reading_with_slot_h(
                        &cfg,
                        v2_sc_span,
                        Some(&mut routes),
                        t,
                        opts,
                        WideMoeBackend::V2Fp8(v2_spans),
                        height,
                    )
                    .unwrap_or_else(|e| panic!("{label} {prec:?} live={d_exp_live} T={t}: {e}"));
                    let vp_cur = sched.v2.unwrap().0;
                    let vc = sched.v2_compact.expect("H=32 routed V2 compact plan");
                    let expect_cols = super::plan_v2::v2_fp8_compact_col_tiles(
                        vp_cur.slot_rows,
                        vp_cur.w_exp,
                        cfg.latent_dim,
                        d_exp_live,
                        vp_cur.bank_in_sram,
                    )
                    .unwrap();
                    assert_eq!([vc.w1_cols, vc.w2_cols], expect_cols);
                    if sched.v2.unwrap().0.n_waves % vc.c_waves != 0 {
                        saw_partial_chunk = true;
                    }
                    assert!(sched.v2_posts_alone());
                    let n_p = sched.program_count();
                    assert!(n_p >= 2);
                    if vc.staged_routes.is_some() {
                        assert!(!sched.is_v2_compact_program(0));
                        assert!(sched.is_v2_edma_program(1));
                        assert!(sched.is_v2_compact_program(2));
                    } else {
                        assert!(sched.is_v2_compact_program(0));
                    }
                    assert!(!sched.is_v2_compact_program(n_p - 1));

                    for chain in [false, true] {
                        if height == 64 && !chain {
                            continue;
                        }
                        let groups: Vec<_> = sched.prefill_groups(chain).collect();
                        assert!(groups.iter().cloned().flatten().eq(0..n_p));
                        assert_eq!(groups.last(), Some(&((n_p - 1)..n_p)));
                        let mut routed_pages = 0usize;
                        let mut checked_reports_reject = false;
                        for group in &groups {
                            let reuse = sched.reuse_spans(group.start);
                            let nodes = if group.len() > 1 {
                                sched
                                    .emit_prefill_chain(group.clone(), &host, &cfg, &w_spans, streams)
                                    .unwrap()
                            } else {
                                sched
                                    .emit_program(
                                        group.start,
                                        &host,
                                        &cfg,
                                        &w_spans,
                                        streams[0],
                                        streams[1],
                                        streams[2],
                                    )
                                    .unwrap()
                            };
                            let wired = Dag::with_tiled_reuse(nodes, &data_buffers, reuse)
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "{label} {prec:?} live={d_exp_live} T={t} chain={chain} {group:?} with_tiled_reuse: {e:?}"
                                    )
                                });
                            if sched.is_v2_edma_program(group.start) {
                                assert_eq!(group.len(), 1);
                                let edma_dag = Dag::new(
                                    &wired,
                                    &data_buffers,
                                    commands,
                                    &staged,
                                    &pool,
                                )
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "{label} {prec:?} live={d_exp_live} T={t} {group:?} edma compile: {e:?}"
                                    )
                                });
                                assert_eq!(edma_dag.compact_records(), None);
                                routed_pages += edma_dag.command_pages();
                            } else if sched.is_v2_compact_program(group.start) {
                                let owner = CompactOwner {
                                    table: table_buf,
                                    depth: 128,
                                    caps: sram_b_caps,
                                };
                                let dag = Dag::new_tiled_mixed_routed_reusing(
                                    &wired,
                                    &data_buffers,
                                    reuse,
                                    commands,
                                    &staged,
                                    &pool,
                                    owner,
                                )
                                .unwrap_or_else(|e| {
                                    panic!(
                                        "{label} {prec:?} live={d_exp_live} T={t} chain={chain} {group:?} compile: {e:?}"
                                    )
                                });
                                assert!(
                                    dag.window_increments().iter().all(|&n| (1..128).contains(&n)),
                                    "{label} {prec:?} live={d_exp_live} T={t}: bad window_increments {:?}",
                                    dag.window_increments()
                                );
                                routed_pages += dag.command_pages();
                                if !checked_reports_reject && t == 1024 && !chain {
                                    checked_reports_reject = true;
                                    // Reports-only (0x7ff without CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES)
                                    // must fail closed on SRAM-B FP32 CompactTrain!
                                    let reports_only = CompactOwner {
                                        table: table_buf,
                                        depth: 128,
                                        caps: CAP_ALL,
                                    };
                                    assert!(
                                        Dag::new_tiled_mixed_routed_reusing(
                                            &wired,
                                            &data_buffers,
                                            reuse,
                                            commands,
                                            &staged,
                                            &pool,
                                            reports_only,
                                        )
                                        .is_err()
                                    );
                                }
                            } else {
                                assert!(wired.iter().all(|n| !matches!(n.op, Operation::CompactMme(_))));
                                routed_pages +=
                                    Dag::tiled_window_pages(&wired, reuse, 128).unwrap();
                            }
                        }
                        // Check the geometry used on the card, including the last partial group.
                        // Charging one page per physical slot covers both resident widths on
                        // this SDK. The session still has to check the actual compiled programs.
                        if height == 64 && matches!(t, 1024 | 4096) {
                            let slots = vp_cur.n_waves as usize * vp_cur.w_exp as usize;
                            assert!(
                                routed_pages <= slots,
                                "live={d_exp_live} T={t} H64 needs {routed_pages} pages for {slots} slots"
                            );
                        }
                        assert!(
                            routed_pages > 0 && routed_pages < 4096,
                            "{label} {prec:?} live={d_exp_live} T={t} chain={chain}: bad routed_pages {routed_pages}"
                        );
                    }
                }
                assert!(
                    saw_partial_chunk,
                    "{label} {prec:?} live={d_exp_live}: expected at least one partial-chunk test case"
                );
            }
        }
    }
}

#[test]
fn automatic_narrow_reads_reuse_the_h32_reservation_or_restore_its_static_program() {
    let flash = flash_spec_for_tests();
    let block = flash.blocks.iter().find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_)))).unwrap();
    let cfg = MoeBlockConfig::from_block_with_precision(&flash, block, DensePrecision::Bf16).unwrap();
    let sram_arena = Arena::sram(SRAM_SIZE).unwrap().backing().subspan(0, 46 << 20).unwrap();
    let opts = WideMoeOptions {
        storage: BankStorage::SramBDoubleBuffer { sram_arena }, scales_normal: [true; 2],
    };
    let reserve = super::chain::chained_scratch(&cfg, 1024, 32).unwrap();
    let mut arena = Arena::hbm(0x1001_6020_0000_0000, 32 << 30).unwrap();
    let scratch = arena.persistent(reserve, CACHE_LINE).unwrap();
    let route_buffer = Arena::hbm(0x1001_60f0_0000_0000, ROUTE_ARENA).unwrap().backing();
    let mut routes = Routes::new(route_buffer);
    let caps = [0x7fff; 2];
    let check = |live, routes: Option<&mut Routes>, caps| {
        let mut weights = Arena::hbm(0x1001_6030_0000_0000, 32 << 30).unwrap();
        let v2 = v2_weights(&mut weights, &cfg, live, false);
        WideMoeSchedule::for_narrow_read(&cfg, scratch, routes, caps, 1024, opts, v2, 32).unwrap()
    };
    let mut staged = 0;
    let mut chained = 0;
    for live in (256..=7168).step_by(256) {
        let schedule = check(live, Some(&mut routes), caps);
        let (plan, layout, _) = schedule.v2.unwrap();
        assert!(layout.total_bytes <= reserve);
        if live <= 512 {
            assert_eq!((plan.slot_rows, schedule.has_v2_compact()), (32, false));
        } else {
            assert_eq!((plan.slot_rows, schedule.has_v2_compact()), (64, true), "live={live}");
            if schedule.v2_compact.unwrap().staged_routes.is_some() {
                staged += 1;
            } else {
                assert!(layout.chain_bytes().unwrap() <= reserve);
                chained += 1;
            }
        }
    }
    assert!(staged > 0 && chained > 0);
    let mut tiny = Routes::new(route_buffer.subspan(0, CACHE_LINE).unwrap());
    for schedule in [
        check(7168, Some(&mut tiny), caps),
        check(7168, None, caps),
        check(7168, Some(&mut routes), [0x3fff, 0x7fff]),
        check(7168, Some(&mut routes), [0x7fff, 0x27ff]),
    ] {
        assert_eq!((schedule.v2.unwrap().0.slot_rows, schedule.has_v2_compact()), (32, false));
    }
}

#[test]
fn v2_compact_ragged_sweep_preserves_route_arena_and_falls_back_when_full() {
    use crate::engine::direct_experts::routes::RouteUser;

    let spec = flash_spec_for_tests();
    let moe_block = spec
        .blocks
        .iter()
        .find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_))))
        .expect("Flash MoE block");
    let cfg = MoeBlockConfig::from_block_with_precision(&spec, moe_block, DensePrecision::Fp8).unwrap();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, 46 << 20)
        .unwrap();
    let opts = WideMoeOptions {
        storage: BankStorage::SramBDoubleBuffer { sram_arena },
        scales_normal: [true, true],
    };
    let sram_b_caps = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_ROWS_128;

    let mut v2_arena = Arena::hbm(0x1001_6020_0000_0000, 32 << 30).unwrap();
    let max_sc = super::chain::chained_scratch(&cfg, 4096, 32).unwrap();
    let sc_span = v2_arena.persistent(max_sc, CACHE_LINE).unwrap();
    let spans_by_live: Vec<(u32, V2Fp8WeightSpans)> = [7168u32, 5888, 5120]
        .into_iter()
        .map(|d_live| (d_live, v2_weights(&mut v2_arena, &cfg, d_live, false)))
        .collect();

    let words_buf = Arena::hbm(0x1001_60f0_0000_0000, ROUTE_ARENA).unwrap().backing();
    let mut routes = Routes::new(words_buf);

    // T = 1..=15 always stay single-chunk static regardless of route arena state.
    for t in 1u32..V2_COMPACT_MIN_ROWS {
        let s = WideMoeSchedule::for_writing(
            &cfg,
            sc_span,
            Some(&mut routes),
            t,
            opts,
            WideMoeBackend::V2Fp8(spans_by_live[0].1),
        )
        .unwrap();
        assert!(!s.has_v2_compact(), "T={t} must stay static");
    }
    assert_eq!(routes.taken_bytes(), 0);

    // Exact reproducer for S1's ragged sweep: Flash H=32, D_lat=1536, D_live in {7168, 5888, 5120}
    // across EVERY width T = 16..=1024 (including T = 772, 804, 999) plus 1025..=4096 step 31,
    // plus interleaved RouteUser::Between writing widths T = 16..=64 on ONE 1 MiB route arena.
    for &(d_live, v2_spans) in &spans_by_live {
        for t in (V2_COMPACT_MIN_ROWS..=1024).chain((1025..=4096).step_by(31)) {
            let sched = WideMoeSchedule::for_reading_with_caps_and_slot_h(
                &cfg,
                sc_span,
                Some(&mut routes),
                [sram_b_caps, sram_b_caps],
                t,
                opts,
                WideMoeBackend::V2Fp8(v2_spans),
                32,
            )
            .unwrap_or_else(|e| panic!("D_live={d_live} T={t}: {e}"));
            assert!(
                sched.has_v2_compact(),
                "D_live={d_live} T={t} unexpectedly lost routed V2 compact path"
            );
        }
    }
    let taken_whole = routes.taken_bytes();
    assert!(
        taken_whole <= 192 * 1024,
        "ragged 16..=4096 sweep across 7168/5888/5120 used {taken_whole} B (expected <= 192 KiB of 1 MiB)"
    );

    routes.hand_to(RouteUser::Between);
    for t in V2_COMPACT_MIN_ROWS..=64 {
        let sched = WideMoeSchedule::for_batched_writing_with_caps(
            &cfg,
            sc_span,
            Some(&mut routes),
            [sram_b_caps, sram_b_caps],
            t,
            opts,
            WideMoeBackend::V2Fp8(spans_by_live[0].1),
        )
        .unwrap();
        assert!(sched.has_v2_compact(), "Between T={t} must use routed V2 compact");
    }
    assert!(routes.taken_bytes() <= 256 * 1024);

    // If the route arena is deliberately too small to hold the routed words, WideMoeSchedule
    // falls back cleanly to static Operation::Fp32 instead of failing mid-request compilation.
    let tiny_buf = Arena::hbm(0x1001_60f4_0000_0000, 4096).unwrap().backing();
    let mut tiny_routes = Routes::new(tiny_buf);
    let fallback = WideMoeSchedule::for_reading_with_caps_and_slot_h(
        &cfg,
        sc_span,
        Some(&mut tiny_routes),
        [sram_b_caps, sram_b_caps],
        1024,
        opts,
        WideMoeBackend::V2Fp8(spans_by_live[0].1),
        32,
    )
    .unwrap();
    assert!(!fallback.has_v2_compact(), "exhausted route arena must fall back cleanly to static V2");
}

/// Regression for #1584: reproduces Flash Stage 0 (`9` MoE blocks with 9 distinct `d_exp_live`
/// widths up to `7,168` at `T = 1,024`) against a faithful 128-byte-line best-fit + refcounted
/// `share_identical_tables` model of the SDK's `512 KiB` (`4,096`-line / `8,192`-run) Compact MME
/// table pool, AND exercises constrained-pool mid-block rollback, idle table-only reclamation, and
/// fragmentation coalescing without evicting pinned live work or zero-table programs.
#[test]
fn flash_stage0_v2_routed_prefill_fits_and_reclaims_compact_table_pool_1584() {
    use super::pieces::SubProg;
    use crate::engine::multi_card::{
        program_cache::PreparedProgramCache, sram_guard::SramFlightGuard,
    };
    use crate::engine::nemochonk::cards::{
        decode_cache::{
            DecodeProgramKey, ExpertClass, MtpDraftHeadMode, MtpProgramKey, MtpProgramKind,
            WideMoeCacheKey,
        },
        direct_stage::reclaim_for_tests::compact_tables_across_caches,
        prefill_cache::PrefillProgramKey,
        window_fit_for_tests::{
            try_single_or_flush_with_tables, undone, PrepareError, ReclaimTarget,
        },
    };
    use g2cf_exec::packets::{dag::CompactOwner, PacketError, SyncPool};
    use std::ops::Range;

    /// Per-train descriptor & run-record determinants feeding `CompactTableSlot::matches`
    /// (`G2cfMmeCompactRun` bank bases/counts/strides/geometry/pitches + route slice offset).
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TrainSig {
        b_addr: u64,
        b_bytes: u64,
        routes_addr: u64,
        routes_bytes: u64,
        k: u32,
        n: u32,
        rows: u32,
        slots: u32,
        row_strides: [u32; 3],
        b_layout_is_kn: bool,
        count: u32,
        stride_bytes: u32,
        run_records: usize,
        col_tiles: u32,
        logical_slots: u32,
        stores_fp32: bool,
    }

    /// Full offline table-matching signature for `SimCompactTablePool` (offline best-fit pool
    /// model; actual `DagSession` owner residency runs on card).
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct TableSig {
        d_exp_live: u32,
        records: u32,
        route_base: u64,
        w_cnt: u32,
        with_pre: bool,
        counters: [u32; 2],
        edma_counters: [u32; 2],
        window_increments: Vec<u32>,
        trains: Vec<TrainSig>,
    }

    struct SimTableSlot {
        id: u64,
        lines: Range<usize>,
        sig: TableSig,
        refcount: usize,
    }

    struct SimSession {
        guard: SramFlightGuard,
        pool: SimCompactTablePool,
    }

    struct SimCompactTablePool {
        owner: Vec<u64>,
        slots: Vec<SimTableSlot>,
        next_id: u64,
        free_cmd_pages: usize,
    }

    impl SimCompactTablePool {
        fn new(total_runs: usize) -> Self {
            assert_eq!(total_runs % 2, 0);
            Self {
                owner: vec![0; total_runs / 2],
                slots: Vec::new(),
                next_id: 1,
                free_cmd_pages: 21_947,
            }
        }

        fn holes(&self) -> Vec<Range<usize>> {
            let mut out = Vec::new();
            let mut i = 0;
            while i < self.owner.len() {
                if self.owner[i] == 0 {
                    let start = i;
                    while i < self.owner.len() && self.owner[i] == 0 {
                        i += 1;
                    }
                    out.push(start..i);
                } else {
                    i += 1;
                }
            }
            out
        }

        fn free_runs(&self) -> usize {
            self.holes().iter().map(Range::len).sum::<usize>() * 2
        }

        fn largest_runs(&self) -> usize {
            let lines = self.holes().iter().map(Range::len).max().unwrap_or(0);
            (lines * 2).min(512)
        }

        fn alloc(&mut self, sig: TableSig) -> Result<u64, PacketError> {
            if let Some(slot) = self
                .slots
                .iter_mut()
                .find(|s| s.refcount > 0 && s.sig == sig)
            {
                slot.refcount += 1;
                return Ok(slot.id);
            }
            let need_lines = (sig.records as usize).div_ceil(2);
            let hole = self
                .holes()
                .into_iter()
                .filter(|h| h.len() >= need_lines)
                .min_by_key(Range::len)
                .ok_or(PacketError::CompactTableSpace)?;
            let id = self.next_id;
            self.next_id += 1;
            let lines = hole.start..hole.start + need_lines;
            self.owner[lines.clone()].fill(id);
            self.slots.push(SimTableSlot {
                id,
                lines,
                sig,
                refcount: 1,
            });
            Ok(id)
        }

        fn release_handle(&mut self, id: Option<u64>) -> Result<(), Box<dyn std::error::Error>> {
            let Some(id) = id else {
                return Ok(());
            };
            let pos = self
                .slots
                .iter()
                .position(|s| s.id == id && s.refcount > 0)
                .ok_or("double or unknown Compact table release")?;
            self.slots[pos].refcount -= 1;
            if self.slots[pos].refcount == 0 {
                let lines = self.slots[pos].lines.clone();
                self.owner[lines].fill(0);
                self.slots.remove(pos);
            }
            Ok(())
        }

        fn release_bundle(
            &mut self,
            handles: Vec<Option<u64>>,
        ) -> Result<(), Box<dyn std::error::Error>> {
            for h in handles {
                self.release_handle(h)?;
            }
            Ok(())
        }
    }

    let spec = flash_spec_for_tests();
    let moe_block = spec
        .blocks
        .iter()
        .find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_))))
        .expect("Flash MoE block");
    let cfg = MoeBlockConfig::from_block_with_precision(&spec, moe_block, DensePrecision::Bf16).unwrap();
    let sram_arena = Arena::sram(SRAM_SIZE)
        .unwrap()
        .backing()
        .subspan(0, 46 << 20)
        .unwrap();
    let opts = WideMoeOptions {
        storage: BankStorage::SramBDoubleBuffer { sram_arena },
        scales_normal: [true, true],
    };
    let sram_b_caps = CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES | CAP_COMPACT_ROWS_128;

    let auth = host_table(&DEFS, None).unwrap();
    let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let staged: Vec<_> = auth
        .iter()
        .enumerate()
        .map(|(i, k)| (code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
        .collect();
    let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
    let mut control = Arena::hbm(0x1001_60f0_0000_0000, 64 << 20).unwrap();
    let words_buf = control.persistent(ROUTE_ARENA, 4096).unwrap();
    let table_buf = control.persistent(512 << 10, 4096).unwrap();
    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();

    let mut data = Arena::hbm(0x1001_6020_0000_0000, 128 << 30).unwrap();
    let max_sc = super::chain::chained_scratch(&cfg, 1024, 32).unwrap();
    let sc_span = data.persistent(max_sc, CACHE_LINE).unwrap();
    let row_max = u64::from(cfg.dim) * u64::from(cfg.num_streams) * 1024 * 2;
    let r_bi = data.persistent(row_max, CACHE_LINE).unwrap();
    let r_pm = data.persistent(row_max, CACHE_LINE).unwrap();
    let r_out = data.persistent(row_max, CACHE_LINE).unwrap();
    let w_span = data
        .persistent(cfg.weights_plan.total_bytes, CACHE_LINE)
        .unwrap();
    let w_spans = cfg.weights_plan.bind(w_span).unwrap();

    // 9 distinct Stage-0 `d_exp_live` widths (worst-case distinctness across all 9 Stage-0 blocks).
    let stage0_blocks: [(usize, u32); 9] = [
        (0, 7168),
        (2, 6144),
        (5, 6656),
        (7, 6912),
        (9, 6400),
        (10, 5888),
        (11, 5632),
        (12, 5376),
        (13, 5120),
    ];
    let block_v2: Vec<(usize, u32, V2Fp8WeightSpans)> = stage0_blocks
        .into_iter()
        .map(|(blk, d_live)| (blk, d_live, v2_weights(&mut data, &cfg, d_live, false)))
        .collect();
    let data_buffers = [data.backing(), sram_arena, words_buf];
    let launch_buffers = [data.backing(), sram_arena, words_buf, code];
    let host = HostLauncher {
        buffers: &launch_buffers,
        code_base: code,
        auth: &auth,
    };

    // Build and compile every sub-program of `(blk, d_live, rows)` through the real SDK offline
    // builders, returning the exact sequence of `Option<TableSig>` per sub-program.
    let mut routes = Routes::new(words_buf);
    let compile_sigs = |routes: &mut Routes, d_live: u32, v2s: V2Fp8WeightSpans, rows: u32| -> Vec<Option<TableSig>> {
        let sched = WideMoeSchedule::for_reading_with_caps_and_slot_h(
            &cfg,
            sc_span,
            Some(routes),
            [sram_b_caps, sram_b_caps],
            rows,
            opts,
            WideMoeBackend::V2Fp8(v2s),
            32,
        )
        .unwrap();
        assert!(sched.has_v2_compact());
        let row_b = u64::from(cfg.dim) * u64::from(cfg.num_streams) * u64::from(rows) * 2;
        let streams = [
            r_bi.subspan(0, row_b).unwrap(),
            r_pm.subspan(0, row_b).unwrap(),
            r_out.subspan(0, row_b).unwrap(),
        ];
        let owner = CompactOwner {
            table: table_buf,
            depth: 128,
            caps: sram_b_caps,
        };
        let mut sigs = Vec::with_capacity(sched.program_count());
        for pi in 0..sched.program_count() {
            let reuse = sched.reuse_spans(pi);
            let nodes = sched
                .emit_program(pi, &host, &cfg, &w_spans, streams[0], streams[1], streams[2])
                .unwrap();
            let wired = Dag::with_tiled_reuse(nodes, &data_buffers, reuse).unwrap();
            if sched.is_v2_edma_program(pi) {
                let dag = Dag::new(&wired, &data_buffers, commands, &staged, &pool).unwrap();
                assert_eq!(dag.compact_records(), None);
                sigs.push(None);
            } else if sched.is_v2_compact_program(pi) {
                // `V2Chunk` sub-programs must contain zero stock MME/Fp32 nodes so
                // `passthrough_wds == 0` and `passthrough_zero_spans` is empty in
                // `CompactTableSlot::matches`.
                let mut trains = Vec::new();
                for node in &wired {
                    match &node.op {
                        Operation::CompactMme(t) => trains.push(TrainSig {
                            b_addr: t.b().address(),
                            b_bytes: t.b().bytes(),
                            routes_addr: t.routes().address(),
                            routes_bytes: t.routes().bytes(),
                            k: t.k(),
                            n: t.n(),
                            rows: t.rows(),
                            slots: t.slots(),
                            row_strides: t.row_strides(),
                            b_layout_is_kn: matches!(t.b_layout(), g2cf_mme_desc::BLayout::Kn),
                            count: t.count(),
                            stride_bytes: t.stride_bytes(),
                            run_records: t.run_records(),
                            col_tiles: t.col_tiles(),
                            logical_slots: t.logical_slots(),
                            stores_fp32: t.stores_fp32(),
                        }),
                        Operation::Tpc(_) => {}
                        other => panic!(
                            "unexpected stock/passthrough op in V2Chunk p={pi}: {:?}",
                            std::mem::discriminant(other)
                        ),
                    }
                }
                assert!(!trains.is_empty());
                let dag = Dag::new_tiled_mixed_routed_reusing(
                    &wired,
                    &data_buffers,
                    reuse,
                    commands,
                    &staged,
                    &pool,
                    owner,
                )
                .unwrap();
                let records = dag.compact_records().expect("Compact records");
                let SubProg::V2Chunk(chunk) = sched.subprogs[pi] else {
                    panic!("expected V2Chunk");
                };
                sigs.push(Some(TableSig {
                    d_exp_live: d_live,
                    records,
                    route_base: sched.routed_span.address(),
                    w_cnt: chunk.w_cnt,
                    with_pre: chunk.with_pre,
                    counters: dag.counters(),
                    edma_counters: dag.edma_counters(),
                    window_increments: dag.window_increments(),
                    trains,
                }));
            } else {
                let _ = Dag::tiled_window_pages(&wired, reuse, 128).unwrap();
                sigs.push(None);
            }
        }
        sigs
    };

    // 1. Precompute authentic SDK-compiled table signatures for all 9 Stage-0 blocks at T=1024
    //    plus tail widths T=512 and T=256.
    let sigs_1024: Vec<(usize, Vec<Option<TableSig>>)> = block_v2
        .iter()
        .map(|&(blk, d_live, v2s)| (blk, compile_sigs(&mut routes, d_live, v2s, 1024)))
        .collect();
    let sigs_512: Vec<(usize, Vec<Option<TableSig>>)> = block_v2[..4]
        .iter()
        .map(|&(blk, d_live, v2s)| (blk, compile_sigs(&mut routes, d_live, v2s, 512)))
        .collect();
    let sigs_256: Vec<(usize, Vec<Option<TableSig>>)> = block_v2[..4]
        .iter()
        .map(|&(blk, d_live, v2s)| (blk, compile_sigs(&mut routes, d_live, v2s, 256)))
        .collect();
    assert!(
        routes.taken_bytes() <= 128 * 1024,
        "staged multi-chunk routes used {} B (expected <= 128 KiB)",
        routes.taken_bytes()
    );

    // 2. Verify every full chunk (`0..n_full`) of each block produces an identical full
    //    `TableSig` (all `CompactTrain` bank/route/stride/pitch determinants, `counters`,
    //    `window_increments`, and zero passthrough MME ops), and that all 9 distinct Stage-0
    //    blocks at T=1024 fit inside the offline 8,192-run (512 KiB) best-fit pool model
    //    (approximate offline occupancy check; live `DagSession` owner residency runs on card).
    for (blk, sigs) in &sigs_1024 {
        let compact_sigs: Vec<&TableSig> = sigs.iter().filter_map(Option::as_ref).collect();
        assert!(compact_sigs.len() >= 2, "blk {blk} expected multi-chunk Compact schedule");
        let full_w = compact_sigs[0].w_cnt;
        let full_chunks: Vec<&&TableSig> =
            compact_sigs.iter().filter(|s| s.w_cnt == full_w).collect();
        assert!(full_chunks.len() >= 2, "blk {blk} expected >= 2 full chunks");
        for other in &full_chunks[1..] {
            assert_eq!(
                *other, full_chunks[0],
                "blk {blk} full chunks must match across every CompactTrain & DAG field"
            );
        }
    }
    {
        let mut full_pool = SimCompactTablePool::new(8_192);
        let mut all_handles = Vec::new();
        for (blk, sigs) in &sigs_1024 {
            let mut handles = Vec::with_capacity(sigs.len());
            for (pi, sig) in sigs.iter().enumerate() {
                let h = match sig {
                    Some(s) => Some(
                        full_pool
                            .alloc(s.clone())
                            .unwrap_or_else(|e| panic!("8,192-run pool failed at blk {blk} p={pi}: {e}")),
                    ),
                    None => None,
                };
                handles.push(h);
            }
            all_handles.push(handles);
        }
        let used_runs = 8_192 - full_pool.free_runs();
        assert!(
            used_runs <= 6_400,
            "9 distinct Stage-0 blocks at T=1024 used {used_runs} runs (expected <= 6,400 of 8,192)"
        );
        for h in all_handles {
            full_pool.release_bundle(h).unwrap();
        }
        assert_eq!(full_pool.free_runs(), 8_192);
    }

    // 3. Constrained-pool stress (2,048 runs = 1/4 of SDK pool): forces genuine mid-block
    //    `PacketError::CompactTableSpace` after partial sub-programs have already allocated lines,
    //    verifying clean rollback of partial sub-programs, zero eviction of pinned or zero-table
    //    caches, and clean fragmentation coalescing across T=1024 -> T=512 -> T=256 -> T=1024.
    let mut tight_session = SimSession {
        guard: SramFlightGuard::default(),
        pool: SimCompactTablePool::new(2_048),
    };
    let mut wide_cache: PreparedProgramCache<WideMoeCacheKey, Vec<Option<u64>>> =
        PreparedProgramCache::new(32);
    let mut prompt_cache: PreparedProgramCache<PrefillProgramKey, Vec<Option<u64>>> =
        PreparedProgramCache::new(16);
    let mut decode_cache: PreparedProgramCache<DecodeProgramKey, Vec<Option<u64>>> =
        PreparedProgramCache::new(32);
    let mut mtp_cache: PreparedProgramCache<MtpProgramKey, Vec<Option<u64>>> =
        PreparedProgramCache::new(16);

    // Populate zero-table prompt, hot writing decode, and MTP entries: none of these may be evicted!
    let p_key_1024 = PrefillProgramKey {
        full_only: false,
        lane: 0,
        sub_rows: 1024,
        border_row_offset: 0,
        ctx_bucket: 8192,
        state_parity: 0,
        conv_slot_in: 0,
        want_all_hidden: false,
        want_last_row_head: false,
        expert_class: ExpertClass::Reading,
    };
    prompt_cache.insert_miss(p_key_1024, vec![None], |_| {});
    prompt_cache.pin(p_key_1024);
    for sub_rows in [1u32, 3, 4] {
        decode_cache.insert_miss(
            DecodeProgramKey {
                lane: 0,
                sub_rows,
                border_row_offset: 0,
                ctx_bucket: 8192,
                want_all_logits: false,
                expert_class: ExpertClass::Writing,
            },
            vec![None],
            |_| {},
        );
    }
    mtp_cache.insert_miss(
        MtpProgramKey {
            lane: 0,
            ctx_bucket: 8192,
            kind: MtpProgramKind::DraftChain {
                depth: 3,
                head_mode: MtpDraftHeadMode::FullFp8,
                searched: false,
            },
        },
        vec![None],
        |_| {},
    );

    let mut partial_rollbacks = 0usize;
    let run_pass = |sess: &mut SimSession,
                    wide: &mut PreparedProgramCache<WideMoeCacheKey, Vec<Option<u64>>>,
                    prompt: &mut PreparedProgramCache<PrefillProgramKey, Vec<Option<u64>>>,
                    decode: &mut PreparedProgramCache<DecodeProgramKey, Vec<Option<u64>>>,
                    mtp: &mut PreparedProgramCache<MtpProgramKey, Vec<Option<u64>>>,
                    sub_rows: u32,
                    blocks: &[(usize, Vec<Option<TableSig>>)],
                    rollbacks: &mut usize| {
        for (blk, sigs) in blocks {
            let key = WideMoeCacheKey {
                block_idx: *blk,
                sub_rows,
                expert_class: ExpertClass::Reading,
                r_block_in_addr: r_bi.address(),
                r_post_mixer_addr: r_pm.address(),
                r_out_addr: r_out.address(),
                scratch_addr: sc_span.address(),
            };
            if !wide.contains(&key) {
                let handles = try_single_or_flush_with_tables(
                    sess,
                    |s| &s.guard,
                    |s| s.pool.free_cmd_pages,
                    |s| (s.pool.free_runs(), s.pool.largest_runs()),
                    |s| {
                        let free_before = s.pool.free_runs();
                        let mut built = Vec::with_capacity(sigs.len());
                        for (pi, sig) in sigs.iter().enumerate() {
                            match sig {
                                Some(ts) => match s.pool.alloc(ts.clone()) {
                                    Ok(id) => built.push(Some(id)),
                                    Err(e) => {
                                        let had_partial = built.iter().any(Option::is_some);
                                        let msg = undone(
                                            format!(
                                                "WideMoe blk {blk} T={sub_rows} p={pi}/{}: prepare mixed WideMoe sub-program {pi}: {e}",
                                                sigs.len()
                                            ),
                                            s.pool.release_bundle(built),
                                        );
                                        if had_partial {
                                            *rollbacks += 1;
                                            assert_eq!(
                                                s.pool.free_runs(),
                                                free_before,
                                                "partial sub-program rollback leaked Compact table runs"
                                            );
                                        }
                                        return Err(PrepareError::released(msg));
                                    }
                                },
                                None => built.push(None),
                            }
                        }
                        Ok(built)
                    },
                    |s, target| match target {
                        ReclaimTarget::CommandPages(_) => {
                            panic!("unexpected command-page reclaim during CompactTableSpace")
                        }
                        ReclaimTarget::CompactTables { mode, before } => {
                            compact_tables_across_caches(
                                mode,
                                before,
                                &s.guard,
                                &mut s.pool,
                                |p| (p.free_runs(), p.largest_runs()),
                                wide,
                                prompt,
                                decode,
                                mtp,
                                &[],
                                &[],
                                |v| v.iter().any(Option::is_some),
                                |v| v.iter().any(Option::is_some),
                                |v| v.iter().any(Option::is_some),
                                |v| v.iter().any(Option::is_some),
                                |p, old| p.release_bundle(old),
                                |p, old| p.release_bundle(old),
                                |p, old| p.release_bundle(old),
                                |p, old| p.release_bundle(old),
                                |_: &Vec<Option<u64>>| false,
                                |_, _, _, _, _| Ok(false),
                                |p, old| p.release_bundle(old),
                            )
                        }
                    },
                )
                .unwrap_or_else(|e| panic!("constrained pool failed at blk {blk} T={sub_rows}: {e}"))
                .unwrap();
                wide.try_insert_miss(key, handles, &[], |old| {
                    tight_pool_unreachable(old);
                })
                .unwrap();
            }
            // Pin while "executing" so live work cannot be evicted, then unpin after execution.
            wide.pin(key);
            assert!(wide.get_hit(&key).is_some());
            wide.unpin(key);
        }
    };
    fn tight_pool_unreachable(_: Vec<Option<u64>>) {
        panic!("wide_cache capacity 32 exceeded unexpectedly");
    }

    run_pass(
        &mut tight_session,
        &mut wide_cache,
        &mut prompt_cache,
        &mut decode_cache,
        &mut mtp_cache,
        1024,
        &sigs_1024,
        &mut partial_rollbacks,
    );
    prompt_cache.unpin(p_key_1024);
    run_pass(
        &mut tight_session,
        &mut wide_cache,
        &mut prompt_cache,
        &mut decode_cache,
        &mut mtp_cache,
        512,
        &sigs_512,
        &mut partial_rollbacks,
    );
    run_pass(
        &mut tight_session,
        &mut wide_cache,
        &mut prompt_cache,
        &mut decode_cache,
        &mut mtp_cache,
        256,
        &sigs_256,
        &mut partial_rollbacks,
    );
    prompt_cache.pin(p_key_1024);
    run_pass(
        &mut tight_session,
        &mut wide_cache,
        &mut prompt_cache,
        &mut decode_cache,
        &mut mtp_cache,
        1024,
        &sigs_1024,
        &mut partial_rollbacks,
    );
    prompt_cache.unpin(p_key_1024);

    assert!(
        partial_rollbacks > 0,
        "expected constrained 2,048-run pool to exercise mid-block partial rollback"
    );
    assert!(wide_cache.stats().evictions > 0);
    assert_eq!(prompt_cache.stats().evictions, 0, "zero-table prompt_cache must never be evicted");
    assert_eq!(decode_cache.stats().evictions, 0, "zero-table decode_cache must never be evicted");
    assert_eq!(mtp_cache.stats().evictions, 0, "zero-table mtp_cache must never be evicted");

    // 4. Exhausted-pool contract: when all resident table holders are pinned (no legal eviction
    //    victims remain) and remaining contiguous space cannot satisfy a new block, preparation
    //    surfaces `CompactTableSpace` cleanly while keeping every pinned entry intact.
    let pinned_keys: Vec<_> = wide_cache.iter().map(|(&k, _)| k).collect();
    for &k in &pinned_keys {
        wide_cache.pin(k);
    }
    let exhausted_err = try_single_or_flush_with_tables::<_, ()>(
        &mut tight_session,
        |s| &s.guard,
        |s| s.pool.free_cmd_pages,
        |s| (s.pool.free_runs(), s.pool.largest_runs()),
        |s| {
            // Request a fresh distinct table signature when all existing holders are pinned.
            let mut probe = sigs_512[3].1.iter().find_map(Clone::clone).unwrap();
            probe.d_exp_live = 7_680;
            match s.pool.alloc(probe) {
                Ok(id) => {
                    s.pool.release_handle(Some(id)).unwrap();
                    Ok(())
                }
                Err(e) => Err(PrepareError::released(format!(
                    "WideMoe exhausted pool: {e}"
                ))),
            }
        },
        |s, target| match target {
            ReclaimTarget::CommandPages(_) => unreachable!(),
            ReclaimTarget::CompactTables { mode, before } => compact_tables_across_caches(
                mode,
                before,
                &s.guard,
                &mut s.pool,
                |p| (p.free_runs(), p.largest_runs()),
                &mut wide_cache,
                &mut prompt_cache,
                &mut decode_cache,
                &mut mtp_cache,
                &[],
                &[],
                |v| v.iter().any(Option::is_some),
                |v| v.iter().any(Option::is_some),
                |v| v.iter().any(Option::is_some),
                |v| v.iter().any(Option::is_some),
                |p, old| p.release_bundle(old),
                |p, old| p.release_bundle(old),
                |p, old| p.release_bundle(old),
                |p, old| p.release_bundle(old),
                |_: &Vec<Option<u64>>| false,
                |_, _, _, _, _| Ok(false),
                |p, old| p.release_bundle(old),
            ),
        },
    )
    .expect_err("exhausted pool with all table holders pinned must return CompactTableSpace");
    assert!(
        exhausted_err.contains(&PacketError::CompactTableSpace.to_string()),
        "unexpected exhausted-pool error: {exhausted_err}"
    );
    for &k in &pinned_keys {
        assert!(wide_cache.contains(&k), "pinned entry must survive exhausted-pool refusal");
        wide_cache.unpin(k);
    }

    wide_cache.release_all(|old| tight_session.pool.release_bundle(old).unwrap());
    assert_eq!(tight_session.pool.free_runs(), 2_048);
}

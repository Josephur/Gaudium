//! Tests of the streamed upload of FP8 experts against the plain one.

use super::*;
use super::super::super::upload::{scan_with_threads as scan_moe_live_weights_with_threads, scan_moe_live_weights_with_pool};

fn emit_moe_block_weights_v2(
    v2_plan: &V2Fp8WeightsPlan,
    scan: &MoeLiveScan,
    block: &BlockSpec,
    store: &SafetensorsStore,
    slice_bytes: u64,
    threads: usize,
    emit: impl FnMut(&str, u64, Vec<u8>) -> Result<(), String>,
) -> Result<(V2UploadStats, V2PhaseTimes), String> {
    let (moe, meta) = validate_v2_block_and_exp_meta(v2_plan, scan, block, slice_bytes)?;
    emit_v2_pool(&V2PoolUploadDesc::from(v2_plan), scan, moe, store, meta, threads, emit)
}

struct SyntheticV2Fixture {
    dir: std::path::PathBuf,
    store: SafetensorsStore,
    block: BlockSpec,
    base_plan: MoeWeightsPlan,
}

impl Drop for SyntheticV2Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn build_synthetic_v2_fixture(
    tag: &str,
    e_cnt: usize,
    d_exp: usize,
    d_lat: usize,
    live_counts: &[usize],
    ovf_experts: &[usize],
) -> SyntheticV2Fixture {
    assert_eq!(live_counts.len(), e_cnt);
    let rb1 = d_lat / 2;
    let rs1 = d_lat / 32;
    let rb2 = d_exp / 2;
    let rs2 = d_exp / 32;
    build_synthetic_v2_fixture_with_experts(
        tag,
        e_cnt,
        d_exp,
        d_lat,
        |e, w1c, w1s, w2c, w2s| {
            w1s.fill(120);
            w2s.fill(120);
            let n_live = live_counts[e];
            for j in 0..n_live {
                for cp in 0..rb1 {
                    let lo = (((e + j + cp) % 15) + 1) as u8;
                    let hi = (((e * 3 + j + cp * 2) % 15) + 1) as u8;
                    w1c[j * rb1 + cp] = lo | (hi << 4);
                }
                for b in 0..rs1 {
                    w1s[j * rs1 + b] = 115 + ((e + j + b) % 9) as u8;
                }
                for n in 0..d_lat {
                    let code = (((e + n + j * 5) % 15) + 1) as u8;
                    let dst = &mut w2c[n * rb2 + (j >> 1)];
                    if (j & 1) == 0 {
                        *dst = (*dst & 0xF0) | code;
                    } else {
                        *dst = (*dst & 0x0F) | (code << 4);
                    }
                }
            }
            let inject_ovf = ovf_experts.contains(&e);
            for n in 0..d_lat {
                for b in 0..rs2 {
                    w2s[n * rs2 + b] = if inject_ovf && n == 3 && b == 0 {
                        104
                    } else {
                        116 + ((e + n + b) % 8) as u8
                    };
                }
            }
        },
    )
}

fn build_synthetic_v2_fixture_with_experts(
    tag: &str,
    e_cnt: usize,
    d_exp: usize,
    d_lat: usize,
    mut fill_expert: impl FnMut(usize, &mut [u8], &mut [u8], &mut [u8], &mut [u8]),
) -> SyntheticV2Fixture {
    use crate::engine::nemochonk::spec::{
        BlockKind, BlockResidualFlow, DsaSharing, FfnSpec, MixerSpec, ResidualProducer,
        ResidualReadRef, ResidualStage, ResidualWriteRef, RoutedExpertsSpec,
        SparseMqaBlockTensors, TensorDtype, WeightFormat,
    };
    use std::io::Write;

    let dim = 256usize;
    let shared_hid = 256usize;
    let num_streams = 3usize;
    let rb1 = d_lat / 2;
    let rs1 = d_lat / 32;
    let rb2 = d_exp / 2;
    let rs2 = d_exp / 32;

    let dir = std::env::temp_dir().join(format!(
        "gaudium-v2-fix-{tag}-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    let mut payload: Vec<u8> = Vec::new();
    let mut entries: Vec<String> = Vec::new();
    let mut add_tensor = |name: &str, dtype: &str, shape: &[u64], bytes: &[u8]| {
        let off0 = payload.len();
        payload.extend_from_slice(bytes);
        let off1 = payload.len();
        let shape_s = shape
            .iter()
            .map(|x| x.to_string())
            .collect::<Vec<_>>()
            .join(",");
        entries.push(format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape_s}],\"data_offsets\":[{off0},{off1}]}}"
        ));
    };

    let f32_s = vec![0x3F80_0000u32.to_le_bytes(); num_streams]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let bf16_d = vec![0x3F80u16.to_le_bytes(); dim]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let bf16_lat = vec![0x3F80u16.to_le_bytes(); d_lat]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let bf16_gate = vec![0x3F80u16.to_le_bytes(); e_cnt * dim]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let f32_bias = vec![0u8; e_cnt * 4];
    let bf16_down = vec![0x3F80u16.to_le_bytes(); d_lat * dim]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let bf16_up = vec![0x3F80u16.to_le_bytes(); dim * d_lat]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let bf16_sh1 = vec![0x3F80u16.to_le_bytes(); shared_hid * dim]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();
    let bf16_sh2 = vec![0x3F80u16.to_le_bytes(); dim * shared_hid]
        .into_iter()
        .flatten()
        .collect::<Vec<u8>>();

    add_tensor("sc_r", "F32", &[num_streams as u64], &f32_s);
    add_tensor("sc_n", "BF16", &[dim as u64], &bf16_d);
    add_tensor("sh_r", "F32", &[num_streams as u64], &f32_s);
    add_tensor("sh_n", "BF16", &[dim as u64], &bf16_d);
    add_tensor("ff_w", "F32", &[num_streams as u64], &f32_s);
    add_tensor("ff_ret", "F32", &[num_streams as u64], &f32_s);
    add_tensor("gate", "BF16", &[e_cnt as u64, dim as u64], &bf16_gate);
    add_tensor("bias", "F32", &[e_cnt as u64], &f32_bias);
    add_tensor("down", "BF16", &[d_lat as u64, dim as u64], &bf16_down);
    add_tensor("lnorm", "BF16", &[d_lat as u64], &bf16_lat);
    add_tensor("up", "BF16", &[dim as u64, d_lat as u64], &bf16_up);
    add_tensor("sh1", "BF16", &[shared_hid as u64, dim as u64], &bf16_sh1);
    add_tensor("sh2", "BF16", &[dim as u64, shared_hid as u64], &bf16_sh2);

    for e in 0..e_cnt {
        let mut w1c = vec![0u8; d_exp * rb1];
        let mut w1s = vec![120u8; d_exp * rs1];
        let mut w2c = vec![0u8; d_lat * rb2];
        let mut w2s = vec![120u8; d_lat * rs2];
        fill_expert(e, &mut w1c, &mut w1s, &mut w2c, &mut w2s);
        add_tensor(
            &format!("layers.0.experts.{e}.w1.weight"),
            "U8",
            &[d_exp as u64, rb1 as u64],
            &w1c,
        );
        add_tensor(
            &format!("layers.0.experts.{e}.w1.weight_scale"),
            "U8",
            &[d_exp as u64, rs1 as u64],
            &w1s,
        );
        add_tensor(
            &format!("layers.0.experts.{e}.w2.weight"),
            "U8",
            &[d_lat as u64, rb2 as u64],
            &w2c,
        );
        add_tensor(
            &format!("layers.0.experts.{e}.w2.weight_scale"),
            "U8",
            &[d_lat as u64, rs2 as u64],
            &w2s,
        );
    }

    let header = format!("{{{}}}", entries.join(","));
    let hbytes = header.as_bytes();
    let mut f = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    f.write_all(&(hbytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(hbytes).unwrap();
    f.write_all(&payload).unwrap();
    drop(f);

    let store = SafetensorsStore::open(&dir).unwrap();
    let mk_t = |name: &str, shape: Vec<u64>, dtype: TensorDtype| TensorSpec {
        name: name.into(),
        shape,
        dtype,
        shard: None,
    };
    let mk_l = |name: &str, out_f: u64, in_f: u64| LinearWeightSpec {
        weight: mk_t(name, vec![out_f, in_f], TensorDtype::Bf16),
        scale: None,
        format: WeightFormat::Bf16,
        out_features: out_f,
        in_features: in_f,
    };
    let moe = MoeBlockTensors {
        gate: mk_l("gate", e_cnt as u64, dim as u64),
        router_biases: mk_t("bias", vec![e_cnt as u64], TensorDtype::F32),
        routed_expert_down_proj: mk_l("down", d_lat as u64, dim as u64),
        routed_expert_norm: mk_t("lnorm", vec![d_lat as u64], TensorDtype::Bf16),
        routed_expert_up_proj: mk_l("up", dim as u64, d_lat as u64),
        shared_w1: mk_l("sh1", shared_hid as u64, dim as u64),
        shared_w2: mk_l("sh2", dim as u64, shared_hid as u64),
        experts: RoutedExpertsSpec {
            prefix: "layers.0.experts".into(),
            num_experts: e_cnt as u64,
            latent_dim: d_lat as u64,
            expert_hidden_dim: d_exp as u64,
            format: WeightFormat::Mxfp4 { block_size: 32 },
        },
    };
    let dummy_lin = mk_l("up", 1, 1);
    let block = BlockSpec {
        block_idx: 0,
        mixer_sublayer_idx: 0,
        ffn_sublayer_idx: Some(1),
        mixer_ckpt_layer: 0,
        ffn_ckpt_layer: Some(0),
        kind: BlockKind::SparseMqaShortcutMoe,
        mixer: MixerSpec::SparseMqa(SparseMqaBlockTensors {
            wq: dummy_lin.clone(),
            wk: dummy_lin.clone(),
            wv: dummy_lin.clone(),
            wo: dummy_lin,
            sharing: DsaSharing::Full,
            indexer_source_block: 0,
            indexer: None,
        }),
        ffn: Some(FfnSpec::ShortcutMoe(moe)),
        residual: BlockResidualFlow {
            reads: vec![
                ResidualReadRef {
                    source: ResidualStage::BlockInput,
                    consumer: ResidualConsumer::ShortcutRoutedMoe,
                    read_logit: mk_t("sc_r", vec![num_streams as u64], TensorDtype::F32),
                    norm_weight: mk_t("sc_n", vec![dim as u64], TensorDtype::Bf16),
                },
                ResidualReadRef {
                    source: ResidualStage::PostMixer,
                    consumer: ResidualConsumer::SharedExpert,
                    read_logit: mk_t("sh_r", vec![num_streams as u64], TensorDtype::F32),
                    norm_weight: mk_t("sh_n", vec![dim as u64], TensorDtype::Bf16),
                },
            ],
            writes: vec![ResidualWriteRef {
                producer: ResidualProducer::CombinedMoe,
                stage_out: ResidualStage::BlockOutput,
                max_forget: 1.0,
                write_logit: mk_t("ff_w", vec![num_streams as u64], TensorDtype::F32),
                retention_logit: mk_t("ff_ret", vec![num_streams as u64], TensorDtype::F32),
            }],
        },
    };
    let mut base_plan = MoeWeightsPlan {
        block_idx: 0,
        dim: dim as u32,
        num_streams: num_streams as u32,
        num_experts: e_cnt as u32,
        top_k: 8,
        latent_dim: d_lat as u32,
        expert_hidden_dim: d_exp as u32,
        shared_hidden_dim: shared_hid as u32,
        shared_precision: DensePrecision::Bf16,
        latent_precision: DensePrecision::Bf16,
        down_proj_scale: None,
        up_proj_scale: None,
        shortcut_read_logit: SpanSlice { offset: 0, bytes: (num_streams * 4) as u64 },
        shortcut_norm_w: SpanSlice { offset: 0, bytes: (dim * 2) as u64 },
        ffn_read_logit: SpanSlice { offset: 0, bytes: (num_streams * 4) as u64 },
        ffn_norm_w: SpanSlice { offset: 0, bytes: (dim * 2) as u64 },
        ffn_write_logit: SpanSlice { offset: 0, bytes: (num_streams * 4) as u64 },
        ffn_retention_logit: SpanSlice { offset: 0, bytes: (num_streams * 4) as u64 },
        gate_w: SpanSlice { offset: 0, bytes: (e_cnt * dim * 2) as u64 },
        router_biases: SpanSlice { offset: 0, bytes: (e_cnt * 4) as u64 },
        down_proj_w: SpanSlice { offset: 0, bytes: (d_lat * dim * 2) as u64 },
        latent_norm_w: SpanSlice { offset: 0, bytes: (d_lat * 2) as u64 },
        up_proj_w: SpanSlice { offset: 0, bytes: (dim * d_lat * 2) as u64 },
        shared_w1: SpanSlice { offset: 0, bytes: (shared_hid * dim * 2) as u64 },
        shared_w1_scale: None,
        shared_w2: SpanSlice { offset: 0, bytes: (dim * shared_hid * 2) as u64 },
        shared_w2_scale: None,
        w1_extents: W4Format::MXFP4.tiled_extents(d_exp as u64, d_lat as u64, e_cnt as u64).unwrap(),
        w1_codes: SpanSlice { offset: 0, bytes: 0 },
        w1_scales: SpanSlice { offset: 0, bytes: 0 },
        w2_extents: W4Format::MXFP4.tiled_extents(d_lat as u64, d_exp as u64, e_cnt as u64).unwrap(),
        w2_codes: SpanSlice { offset: 0, bytes: 0 },
        w2_scales: SpanSlice { offset: 0, bytes: 0 },
        total_bytes: 0,
        host_upload_scratch: 0,
    };
    base_plan.total_bytes = base_plan.w1_extents.code_bytes
        + base_plan.w1_extents.scale_bytes
        + base_plan.w2_extents.code_bytes
        + base_plan.w2_extents.scale_bytes;
    SyntheticV2Fixture {
        dir,
        store,
        block,
        base_plan,
    }
}

#[test]
fn enqueue_moe_block_weights_v2_matches_sync_reference_across_thread_counts() {
    use g2cf_exec::arena::Arena;

    // E=130 (> 2 * V2_STREAM_BATCH=64), d_exp=512, d_lat=512 (nt2=2 latent tiles), including
    // a fully dead expert (e=5), experts straddling 256-row W1 tiles, and >8,192 W2 pairs in
    // one 64-expert batch so a 2 MiB chunk splits W2 interior pieces on both tq=0 and tq=1!
    let e_cnt = 130usize;
    let d_exp = 512usize;
    let d_lat = 512usize;
    let mut live_counts = Vec::with_capacity(e_cnt);
    for e in 0..e_cnt {
        if e == 5 {
            live_counts.push(0); // fully dead expert -> l_live4=0, w2_pairs=2
        } else if e < 64 {
            // 63 live experts * ~280 live cols -> ~8,820 W2 pairs (> 8,192 = 2 MiB / 256!)
            live_counts.push(260 + ((e * 19) % 44));
        } else {
            live_counts.push(24 + ((e * 37) % 340));
        }
    }
    let ovf_experts: Vec<usize> = (0..e_cnt).filter(|e| e % 17 == 0 && *e != 5).collect();
    let fix = build_synthetic_v2_fixture("parity", e_cnt, d_exp, d_lat, &live_counts, &ovf_experts);

    let scan1 = scan_moe_live_weights_with_threads(&fix.base_plan, &fix.block, &fix.store, 1).unwrap();
    let scan4 = scan_moe_live_weights_with_threads(&fix.base_plan, &fix.block, &fix.store, 4).unwrap();
    assert_eq!(scan1.total_w1_tiles, scan4.total_w1_tiles);
    assert_eq!(scan1.total_w2_pairs, scan4.total_w2_pairs);
    assert_eq!(scan1.sum_live, scan4.sum_live);
    assert_eq!(scan1.scales_normal, scan4.scales_normal);
    for (a, b) in scan1.experts.iter().zip(&scan4.experts) {
        assert_eq!(a.live_j, b.live_j);
        assert_eq!(a.l_live4, b.l_live4);
        assert_eq!(a.w2_ovf_entries, b.w2_ovf_entries);
    }

    let packed_plan = V2Fp8WeightsPlan::from_scan(&fix.base_plan, &scan1).unwrap();
    let expanded_plan = packed_plan.expanded().unwrap();
    // Verify batch 0 exceeds 8,192 W2 pairs (> 2 MiB per latent tile) to force nonzero piece offsets.
    let batch0_pairs: usize = scan1.experts[..V2_STREAM_BATCH]
        .iter()
        .map(|ex| ((ex.l_live4 / 2).max(2)) as usize)
        .sum();
    assert!(batch0_pairs > 8192, "expected >8192 W2 pairs in batch 0, got {batch0_pairs}");

    for (kind, v2_plan) in [("packed", &packed_plan), ("expanded", &expanded_plan)] {
        let total = v2_plan.total_bytes;
        let base_pad = 4096u64; // nonzero base offset in HBM arena
        let arena_sz = (base_pad + total * 2 + 4096).next_multiple_of(4096);
        let backing = Arena::hbm(0x1001_6000_0000_0000, arena_sz).unwrap().backing();
        let base0 = backing.subspan(base_pad, total).unwrap();
        let base1 = backing.subspan(base_pad + total.next_multiple_of(4096), total).unwrap();

        // Build 1-thread reference HBM image: dense via pool + routed via sync `emit_moe_block_weights_v2(..., 1)`.
        let mut ref_hbm = vec![0xA5u8; total as usize];
        direct_load::packing::run_with_chunk(
            1,
            2 << 20,
            |link| {
                link.pool(|pool| {
                    enqueue_moe_dense_weights(pool, base0, &v2_plan.base, &fix.block, &fix.store, false, [false; 2])?;
                    Ok(())
                })
            },
            |piece, bytes| {
                let off = (piece.part.address() - base0.address()) as usize;
                ref_hbm[off..off + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
        )
        .unwrap();
        let (ref_stats, _) = emit_moe_block_weights_v2(
            v2_plan,
            &scan1,
            &fix.block,
            &fix.store,
            total,
            1,
            |_, rel_off, bytes| {
                let off = rel_off as usize;
                ref_hbm[off..off + bytes.len()].copy_from_slice(&bytes);
                Ok(())
            },
        )
        .unwrap();
        assert!(ref_stats.w2_ovf_entries > 0, "{kind}: expected overflow entries");

        // Test N = 1, 2, 10 across TWO consecutive blocks sharing one V2BatchLimiter, using
        // 2 MiB chunks (matching pinned card buffers) and verifying retained-batch bounds.
        for threads in [1usize, 2, 10] {
            let mut got0 = vec![0xA5u8; total as usize];
            let mut got1 = vec![0xA5u8; total as usize];
            let mut w2_t1_nonzero_at = false;
            let limiter = V2BatchLimiter::for_threads(threads);
            let limiter_ref = &limiter;
            let ((s0, s1), _) = direct_load::packing::run_with_chunk(
                threads,
                2 << 20,
                |link| {
                    link.pool(|pool| {
                        let pool_scan = scan_moe_live_weights_with_pool(
                            &fix.base_plan,
                            &fix.block,
                            &fix.store,
                            pool,
                        )?;
                        assert_eq!(pool_scan.sum_live, scan1.sum_live);
                        let (s0, t0) = enqueue_moe_block_weights_v2_with_pool(
                            pool,
                            base0,
                            v2_plan,
                            &pool_scan,
                            &fix.block,
                            &fix.store,
                            limiter_ref, false, [false; 2],
                        )?;
                        let (s1, t1) = enqueue_moe_block_weights_v2_with_pool(
                            pool,
                            base1,
                            v2_plan,
                            &pool_scan,
                            &fix.block,
                            &fix.store,
                            limiter_ref, false, [false; 2],
                        )?;
                        assert!(t0.pack_secs >= 0.0 && t1.assemble_secs >= 0.0);
                        Ok((s0, s1))
                    })
                },
                |piece, bytes| {
                    if piece.name.contains(".w2_codes.") && piece.name.ends_with(".t1")
                        && piece.part.address() > piece.whole.address()
                    {
                        w2_t1_nonzero_at = true;
                    }
                    if piece.part.address() < base1.address() {
                        let off = (piece.part.address() - base0.address()) as usize;
                        got0[off..off + bytes.len()].copy_from_slice(bytes);
                    } else {
                        let off = (piece.part.address() - base1.address()) as usize;
                        got1[off..off + bytes.len()].copy_from_slice(bytes);
                    }
                    Ok(())
                },
            )
            .unwrap();

            let max_expected = if threads == 1 { 1 } else { 2 };
            assert!(
                limiter.peak_live_batches() <= max_expected,
                "{kind} t={threads}: peak_live_batches {} > {max_expected}",
                limiter.peak_live_batches()
            );
            assert_eq!(limiter.live_batches(), 0, "{kind} t={threads}: leaked batch permit");
            if kind == "packed" {
                assert!(w2_t1_nonzero_at, "t={threads}: expected nonzero piece offset in tq=1");
            }
            for s in [s0, s1] {
                assert_eq!(s.w2_ovf_entries, ref_stats.w2_ovf_entries, "{kind} t={threads}");
                assert_eq!(s.w1_total_tiles, ref_stats.w1_total_tiles, "{kind} t={threads}");
                assert_eq!(s.w2_pairs_total, ref_stats.w2_pairs_total, "{kind} t={threads}");
            }
            assert_eq!(got0, ref_hbm, "{kind} blk0 HBM bytes differ at t={threads}");
            assert_eq!(got1, ref_hbm, "{kind} blk1 HBM bytes differ at t={threads}");
        }
    }
}

#[test]
fn enqueue_moe_block_weights_v2_stale_plan_refuses_before_emitting_any_piece() {
    use g2cf_exec::arena::Arena;

    // Exact N2 stale-plan scenario: E=64, d_exp=512, d_lat=256.
    // Old l_live4: [252, 12, 4, 4, ...] -> W1 tiles = 64, W2 pairs lo/hi identical to new!
    // New l_live4: [260, 4, 4, 4, ...]  -> W1 tiles = 65, SAME W2 pairs lo/hi!
    let e_cnt = 64usize;
    let d_exp = 512usize;
    let d_lat = 256usize;
    let mut old_counts = vec![4usize; e_cnt];
    old_counts[0] = 252;
    old_counts[1] = 12;
    let mut new_counts = vec![4usize; e_cnt];
    new_counts[0] = 260;
    new_counts[1] = 4;

    let fix_old = build_synthetic_v2_fixture("stale_old", e_cnt, d_exp, d_lat, &old_counts, &[]);
    let fix_new = build_synthetic_v2_fixture("stale_new", e_cnt, d_exp, d_lat, &new_counts, &[]);
    let fix_ovf = build_synthetic_v2_fixture("stale_ovf", e_cnt, d_exp, d_lat, &old_counts, &[0]);

    let scan_old = scan_moe_live_weights_with_threads(&fix_old.base_plan, &fix_old.block, &fix_old.store, 1).unwrap();
    let scan_new = scan_moe_live_weights_with_threads(&fix_new.base_plan, &fix_new.block, &fix_new.store, 1).unwrap();
    let scan_ovf = scan_moe_live_weights_with_threads(&fix_ovf.base_plan, &fix_ovf.block, &fix_ovf.store, 1).unwrap();

    let plan_old_p = V2Fp8WeightsPlan::from_scan(&fix_old.base_plan, &scan_old).unwrap();
    let plan_new_p = V2Fp8WeightsPlan::from_scan(&fix_new.base_plan, &scan_new).unwrap();
    let plan_ovf_p = V2Fp8WeightsPlan::from_scan(&fix_ovf.base_plan, &scan_ovf).unwrap();
    // Confirm exact precondition: same W2 half totals, 64 vs 65 W1 tiles; and raw 0 vs 1 overflow
    // shares padded w2_ovf_entries == 1 but differs in has_ovf!
    assert_eq!((plan_old_p.w2_pairs_lo, plan_old_p.w2_pairs_hi), (plan_new_p.w2_pairs_lo, plan_new_p.w2_pairs_hi));
    assert_eq!((plan_old_p.w1_total_tiles, plan_new_p.w1_total_tiles), (64, 65));
    assert_eq!((plan_old_p.w2_ovf_entries, plan_ovf_p.w2_ovf_entries), (1, 1));
    assert!(!plan_old_p.has_ovf && plan_ovf_p.has_ovf);

    let plan_old_e = plan_old_p.expanded().unwrap();
    let plan_ovf_e = plan_ovf_p.expanded().unwrap();

    let assert_zero_pieces_refused = |label: &str, plan: &V2Fp8WeightsPlan, scan: &MoeLiveScan, fix: &SyntheticV2Fixture, slice_len: u64| {
        let base = Arena::hbm(0x1001_6000_0000_0000, slice_len.next_multiple_of(4096))
            .unwrap()
            .backing()
            .subspan(0, slice_len)
            .unwrap();
        let mut emitted = 0usize;
        let limiter = V2BatchLimiter::for_threads(2);
        let res = direct_load::packing::run(
            2,
            |link| {
                link.pool(|pool| {
                    enqueue_moe_block_weights_v2_with_pool(
                        pool, base, plan, scan, &fix.block, &fix.store, &limiter, false, [false; 2],
                    )?;
                    Ok(())
                })
            },
            |_, _| {
                emitted += 1;
                Ok(())
            },
        );
        assert!(res.is_err(), "{label}: expected refusal");
        assert_eq!(emitted, 0, "{label}: stale/invalid plan emitted {emitted} pieces (must be 0!)");
        assert_eq!(limiter.live_batches(), 0);
    };

    // 1. Stale W1 tile split (64 vs 65) with identical W2 pair totals — Packed & Expanded.
    assert_zero_pieces_refused("packed_stale_w1", &plan_old_p, &scan_new, &fix_new, plan_new_p.total_bytes);
    assert_zero_pieces_refused("expanded_stale_w1", &plan_old_e, &scan_new, &fix_new, plan_new_p.expanded().unwrap().total_bytes);

    // 2. Raw overflow 0 vs 1 (both have padded w2_ovf_entries == 1, same total_bytes) — Packed & Expanded.
    assert_zero_pieces_refused("packed_ovf_0_vs_1", &plan_old_p, &scan_ovf, &fix_ovf, plan_ovf_p.total_bytes);
    assert_zero_pieces_refused("packed_ovf_1_vs_0", &plan_ovf_p, &scan_old, &fix_old, plan_old_p.total_bytes);
    assert_zero_pieces_refused("expanded_ovf_0_vs_1", &plan_old_e, &scan_ovf, &fix_ovf, plan_ovf_e.total_bytes);
    assert_zero_pieces_refused("expanded_ovf_1_vs_0", &plan_ovf_e, &scan_old, &fix_old, plan_old_e.total_bytes);

    // 3. Moved slice with unchanged total_bytes.
    let mut moved = plan_old_p.clone();
    moved.exp_meta.offset += 128;
    assert_zero_pieces_refused("packed_moved_slice", &moved, &scan_old, &fix_old, moved.total_bytes + 128);

    // 4. Undersized HBM slice refusal emits zero pieces.
    assert_zero_pieces_refused("packed_undersized", &plan_old_p, &scan_old, &fix_old, plan_old_p.total_bytes - 128);
    assert_zero_pieces_refused("expanded_undersized", &plan_old_e, &scan_old, &fix_old, plan_old_e.total_bytes - 128);
}

#[test]
fn emit_moe_block_weights_v2_preserves_odd_expert_high_half() {
    // Odd E=3: e_half=1, high half has e=1 and e=2. Verify e=1 is NOT overwritten with zeros
    // by a third iteration in `emit_moe_block_weights_v2`.
    let fix = build_synthetic_v2_fixture("odd3", 3, 512, 256, &[32, 64, 48], &[]);
    let scan = scan_moe_live_weights_with_threads(&fix.base_plan, &fix.block, &fix.store, 1).unwrap();
    let v2_plan = V2Fp8WeightsPlan::from_scan(&fix.base_plan, &scan).unwrap();
    let total = v2_plan.total_bytes;
    let mut sync_hbm = vec![0xA5u8; total as usize];
    emit_moe_block_weights_v2(
        &v2_plan,
        &scan,
        &fix.block,
        &fix.store,
        total,
        1,
        |_, rel_off, bytes| {
            let off = rel_off as usize;
            sync_hbm[off..off + bytes.len()].copy_from_slice(&bytes);
            Ok(())
        },
    )
    .unwrap();

    let V2Matrices::Packed { w2_codes_hi, .. } = v2_plan.matrices else {
        panic!("expected packed");
    };
    let hi_slice = &sync_hbm[w2_codes_hi.offset as usize..(w2_codes_hi.offset + w2_codes_hi.bytes) as usize];
    // Expert 1 occupies pairs 0..32 (first 8,192 bytes of w2_codes_hi) — must be non-zero!
    assert!(hi_slice[..32 * 256].iter().any(|&b| b != 0), "e=1 in w2_codes_hi was zeroed");
    // Expert 2 occupies pairs 32..56 — must also be non-zero!
    assert!(hi_slice[32 * 256..56 * 256].iter().any(|&b| b != 0), "e=2 in w2_codes_hi was zeroed");
    // Final 4 tail pairs (pairs 56..60) must be zero!
    assert!(hi_slice[56 * 256..].iter().all(|&b| b == 0), "w2_codes_hi tail pairs not zero");
}

#[test]
fn enqueue_moe_block_weights_v2_error_releases_all_batches_and_scratch_covers_nano() {
    use g2cf_exec::arena::Arena;

    // 1. Mid-stream sink error on a named `.v2.w2_codes.` piece AFTER batch 1 lookahead has
    //    acquired the 2nd permit (`peak == 2` at N=2) must preserve the original transfer error
    //    and drop every retained batch permit back to 0.
    let fix = build_synthetic_v2_fixture("errdrop", 130, 512, 256, &vec![128; 130], &[0]);
    let scan = scan_moe_live_weights_with_threads(&fix.base_plan, &fix.block, &fix.store, 2).unwrap();
    let v2_plan = V2Fp8WeightsPlan::from_scan(&fix.base_plan, &scan).unwrap();
    let total = v2_plan.total_bytes;
    let base = Arena::hbm(0x1001_6000_0000_0000, total.next_multiple_of(4096))
        .unwrap()
        .backing()
        .subspan(0, total)
        .unwrap();
    let limiter = V2BatchLimiter::for_threads(2);
    let limiter_ref = &limiter;
    let mut failed_piece = String::new();
    let err = direct_load::packing::run_with_chunk(
        2,
        64 << 10,
        |link| {
            link.pool(|pool| {
                enqueue_moe_block_weights_v2_with_pool(
                    pool, base, &v2_plan, &scan, &fix.block, &fix.store, limiter_ref, false, [false; 2],
                )?;
                Ok(())
            })
        },
        |piece, _| {
            if piece.name.contains(".v2.w2_codes.") {
                // Wait briefly if needed until lookahead acquires permit #2 (batch 0 already
                // holds permit #1 and batch 1 lookahead acquires permit #2 before enqueue_batch).
                assert_eq!(
                    limiter_ref.peak_live_batches(),
                    2,
                    "expected 2 simultaneous batch permits before w2_codes transfer"
                );
                failed_piece = piece.name.to_string();
                return Err("simulated card transfer failure".into());
            }
            Ok(())
        },
    )
    .unwrap_err()
    .to_string();
    assert_eq!(err, "simulated card transfer failure");
    assert!(
        failed_piece.contains(".v2.w2_codes."),
        "failure did not occur on a named w2_codes piece: '{failed_piece}'"
    );
    assert_eq!(limiter.peak_live_batches(), 2);
    assert_eq!(limiter.live_batches(), 0, "batch permit leaked on transfer error");

    // 2. Host scratch bound for Nano (d_exp=4096, d_lat=768, E=512, N=10) must exceed two
    //    full 64-expert batches (408 MiB) plus `direct_load::packing::sending(10)`.
    let nano_scratch = v2_stream_host_scratch_bytes(4096, 768, 512, 0, 10).unwrap();
    let min_two_batches_plus_send = (408 << 20) + direct_load::packing::sending(10);
    assert!(
        nano_scratch >= min_two_batches_plus_send,
        "nano host scratch {nano_scratch} < {min_two_batches_plus_send}"
    );
}

#[test]
fn run_v2_sync_assembly_propagates_w1_and_w2_worker_panics() {
    for panic_w1 in [false, true] {
        let mut emitted = false;
        let res: Result<(), String> = (|| {
            run_v2_sync_assembly(
                3,
                move || {
                    if !panic_w1 {
                        panic!("injected sync w2 fill panic");
                    }
                },
                move || {
                    if panic_w1 {
                        panic!("injected sync w1 fill panic");
                    }
                },
                || {},
            )?;
            emitted = true;
            Ok(())
        })();
        assert!(res.is_err(), "panic_w1={panic_w1} must return Err");
        assert!(!emitted, "panic_w1={panic_w1} emitted matrices after worker panic");
    }
}

#[test]
fn v2_post_scan_host_budget_catches_e512_overflow_counterexample_and_exact_boundary() {
    use crate::engine::w4::LiveExpertScan;
    use crate::hostmem::{Group, HostMemory};

    // N2's exact counterexample: E=512, d_exp=4096, d_lat=768, N=1, first 512 cols live per
    // expert, each W2 row having 8 live 32-blocks at scale 109 and 8 at 120 -> 512*768*8 =
    // 3,145,728 residuals (816 MiB raw) while still fitting inside the original routed HBM slice!
    let (e_cnt, d_exp, d_lat) = (512usize, 4096usize, 768usize);
    let mut base = MoeWeightsPlan {
        block_idx: 0,
        dim: 3072,
        num_streams: 3,
        num_experts: e_cnt as u32,
        top_k: 8,
        latent_dim: d_lat as u32,
        expert_hidden_dim: d_exp as u32,
        shared_hidden_dim: 3072,
        shared_precision: DensePrecision::Bf16,
        latent_precision: DensePrecision::Bf16,
        down_proj_scale: None,
        up_proj_scale: None,
        shortcut_read_logit: SpanSlice { offset: 0, bytes: 12 },
        shortcut_norm_w: SpanSlice { offset: 0, bytes: 3072 * 2 },
        ffn_read_logit: SpanSlice { offset: 0, bytes: 12 },
        ffn_norm_w: SpanSlice { offset: 0, bytes: 3072 * 2 },
        ffn_write_logit: SpanSlice { offset: 0, bytes: 12 },
        ffn_retention_logit: SpanSlice { offset: 0, bytes: 12 },
        gate_w: SpanSlice { offset: 0, bytes: (e_cnt * 3072 * 2) as u64 },
        router_biases: SpanSlice { offset: 0, bytes: (e_cnt * 4) as u64 },
        down_proj_w: SpanSlice { offset: 0, bytes: (d_lat * 3072 * 2) as u64 },
        latent_norm_w: SpanSlice { offset: 0, bytes: (d_lat * 2) as u64 },
        up_proj_w: SpanSlice { offset: 0, bytes: (3072 * d_lat * 2) as u64 },
        shared_w1: SpanSlice { offset: 0, bytes: (3072 * 3072 * 2) as u64 },
        shared_w1_scale: None,
        shared_w2: SpanSlice { offset: 0, bytes: (3072 * 3072 * 2) as u64 },
        shared_w2_scale: None,
        w1_extents: W4Format::MXFP4.tiled_extents(d_exp as u64, d_lat as u64, e_cnt as u64).unwrap(),
        w1_codes: SpanSlice { offset: 0, bytes: 0 },
        w1_scales: SpanSlice { offset: 0, bytes: 0 },
        w2_extents: W4Format::MXFP4.tiled_extents(d_lat as u64, d_exp as u64, e_cnt as u64).unwrap(),
        w2_codes: SpanSlice { offset: 0, bytes: 0 },
        w2_scales: SpanSlice { offset: 0, bytes: 0 },
        total_bytes: 0,
        host_upload_scratch: 0,
    };
    base.total_bytes = base.w1_extents.code_bytes
        + base.w1_extents.scale_bytes
        + base.w2_extents.code_bytes
        + base.w2_extents.scale_bytes
        + (64 << 20);

    let per_exp_ovf = (d_lat * 8) as u32; // 6,144 residuals per expert -> 3,145,728 total
    let experts: Vec<LiveExpertScan> = (0..e_cnt)
        .map(|_| LiveExpertScan {
            live_j: (0..512u16).collect(),
            tiles_live: 2,
            pairs_live: 256,
            blk_off: vec![0; d_exp / 32 + 1],
            l_live4: 512,
            w2_ovf_entries: per_exp_ovf,
            w1_scales_normal: true,
            w2_scales_normal: true,
        })
        .collect();
    let scan = MoeLiveScan {
        block_idx: 0,
        d_exp_orig: d_exp as u32,
        d_exp_live: 512,
        total_w1_tiles: (2 * e_cnt) as u32,
        total_w2_pairs: (256 * e_cnt) as u32,
        scales_normal: [true, true],
        min_live: 512,
        max_live: 512,
        sum_live: 512 * e_cnt as u64,
        experts,
        worth_compacting: true,
    };
    let v2_plan = V2Fp8WeightsPlan::from_scan(&base, &scan).unwrap();
    assert_eq!(v2_plan.w2_ovf_entries, 3_145_728);
    assert!(v2_plan.total_bytes <= base.total_bytes, "compacted V2 + 816 MiB ovf fits original HBM");

    let pre_scan_n1 = v2_stream_host_scratch_bytes(d_exp as u64, d_lat as u64, e_cnt as u64, 0, 1).unwrap();
    let draft_scratch = 256u64 << 20;
    let need = v2_post_scan_host_scratch_bytes(&v2_plan, &scan, 1, draft_scratch).unwrap();
    assert!(
        need > pre_scan_n1 + (1600 << 20),
        "post-scan need {need} must include 2x 816 MiB ovf tables + in-batch ovf + draft scratch (pre_scan={pre_scan_n1})"
    );

    // Exact host budget vs 1 byte short:
    assert_eq!(
        check_v2_post_scan_host_budget(&HostMemory::of_host(need), &v2_plan, &scan, 1, 1, draft_scratch),
        Ok(need)
    );
    assert!(
        check_v2_post_scan_host_budget(&HostMemory::of_host(need - 1), &v2_plan, &scan, 1, 1, draft_scratch).is_err()
    );

    // Exact cgroup limit vs 1 byte short:
    let used = 512u64 << 20;
    let cg_ok = HostMemory {
        host_available: 64u64 << 30,
        groups: vec![Group { limit: Some(used + need), high: None, in_use: Some(used) }],
        unread: None,
    };
    let cg_short = HostMemory {
        host_available: 64u64 << 30,
        groups: vec![Group { limit: Some(used + need - 1), high: None, in_use: Some(used) }],
        unread: None,
    };
    assert_eq!(
        check_v2_post_scan_host_budget(&cg_ok, &v2_plan, &scan, 1, 1, draft_scratch),
        Ok(need)
    );
    assert!(
        check_v2_post_scan_host_budget(&cg_short, &v2_plan, &scan, 1, 1, draft_scratch).is_err()
    );

    // Parallel ranks (`world_size = 4`): exact `4 * need` OK vs `4 * need - 1` refused across
    // plain host RAM AND shared ancestor cgroup `limit` AND `high` bounds (even when raw host
    // available memory is abundant, e.g. 64 GiB > 8 * need)!
    assert_eq!(
        check_v2_post_scan_host_budget(&HostMemory::of_host(need * 4), &v2_plan, &scan, 1, 4, draft_scratch),
        Ok(need)
    );
    assert!(
        check_v2_post_scan_host_budget(&HostMemory::of_host(need * 4 - 1), &v2_plan, &scan, 1, 4, draft_scratch).is_err()
    );
    let shared_limit_ok = HostMemory {
        host_available: 64u64 << 30,
        groups: vec![Group { limit: Some(used + need * 4), high: None, in_use: Some(used) }],
        unread: None,
    };
    let shared_limit_short = HostMemory {
        host_available: 64u64 << 30,
        groups: vec![Group { limit: Some(used + need * 4 - 1), high: None, in_use: Some(used) }],
        unread: None,
    };
    assert_eq!(
        check_v2_post_scan_host_budget(&shared_limit_ok, &v2_plan, &scan, 1, 4, draft_scratch),
        Ok(need)
    );
    assert!(
        check_v2_post_scan_host_budget(&shared_limit_short, &v2_plan, &scan, 1, 4, draft_scratch).is_err()
    );
    let shared_high_ok = HostMemory {
        host_available: 64u64 << 30,
        groups: vec![Group { limit: None, high: Some(used + need * 4), in_use: Some(used) }],
        unread: None,
    };
    let shared_high_short = HostMemory {
        host_available: 64u64 << 30,
        groups: vec![Group { limit: None, high: Some(used + need * 4 - 1), in_use: Some(used) }],
        unread: None,
    };
    assert_eq!(
        check_v2_post_scan_host_budget(&shared_high_ok, &v2_plan, &scan, 1, 4, draft_scratch),
        Ok(need)
    );
    assert!(
        check_v2_post_scan_host_budget(&shared_high_short, &v2_plan, &scan, 1, 4, draft_scratch).is_err()
    );

    // Lone-entry `Vec<V2W2OvfEntry>` minimum nonzero capacity (RawVec allocates cap=4 for
    // 268-byte elements): verify post-scan scratch adds >= actual `v.capacity() * size_of`!
    let mut lone_scan = scan.clone();
    for (i, ex) in lone_scan.experts.iter_mut().enumerate() {
        ex.w2_ovf_entries = if i == 0 { 1 } else { 0 };
    }
    let lone_plan = V2Fp8WeightsPlan::from_scan(&base, &lone_scan).unwrap();
    let mut zero_scan = scan.clone();
    for ex in &mut zero_scan.experts {
        ex.w2_ovf_entries = 0;
    }
    let zero_plan = V2Fp8WeightsPlan::from_scan(&base, &zero_scan).unwrap();
    let mut probe_vec: Vec<crate::engine::w4::V2W2OvfEntry> = Vec::new();
    probe_vec.push(crate::engine::w4::V2W2OvfEntry {
        local_n: 0,
        ti: 0,
        q: 0,
        w64: [0.0; 64],
    });
    let lone_actual_cap_bytes =
        (probe_vec.capacity() * std::mem::size_of::<crate::engine::w4::V2W2OvfEntry>()) as u64;
    let lone_need = v2_post_scan_host_scratch_bytes(&lone_plan, &lone_scan, 1, 0).unwrap();
    let zero_need = v2_post_scan_host_scratch_bytes(&zero_plan, &zero_scan, 1, 0).unwrap();
    assert!(
        lone_need >= zero_need + lone_actual_cap_bytes,
        "lone-entry delta {} < actual Vec cap bytes {} (cap={})",
        lone_need.saturating_sub(zero_need),
        lone_actual_cap_bytes,
        probe_vec.capacity()
    );

    // Arithmetic overflow propagates as Err (never falls back to 512 MiB).
    assert!(v2_stream_host_scratch_bytes(u64::MAX, 768, 512, 0, 1).is_err());
    assert!(v2_stream_host_scratch_bytes(4096, 768, 512, u64::MAX, 1).is_err());
}

#[test]
fn v2_low_scale_fresh_plan_preserves_values_and_raw_ovf_in_both_layouts() {
    use crate::engine::nemochonk::spec::FfnSpec;
    use crate::engine::w4::{extract_mxfp4_nibble, mxfp4_value_f32, NibbleOrder};
    use g2cf_exec::arena::Arena;

    // Exercises the full scan -> V2Fp8WeightsPlan -> enqueue_moe_block_weights_v2_with_pool
    // path in both Packed and Expanded layouts on:
    //   Case 1 (has_ovf = false, raw_ovf = 0 -> padded 1 dummy):
    //     - e=0: single nonzero w2 weight at (n=0, j=0) with scale=0 (code=1 -> 2^-128)
    //     - e=1: normal-flagged scale=2 across all blocks (code=2 -> 2^-125)
    //   Case 2 (has_ovf = true, raw_ovf = 1 -> 1 real FP32 residual entry):
    //     - same plus e=0 w2 row n=1 having block 0 scale=11 (code=2) and block 1 scale=0
    //       (code=4 -> 2.0 * 2^-127 = 2^-126, d=-6 overflow!).
    let (e_cnt, d_exp, d_lat) = (2usize, 512usize, 256usize);
    let (rb1, rs1) = (d_lat / 2, d_lat / 32);
    let (rb2, rs2) = (d_exp / 2, d_exp / 32);

    for with_ovf in [false, true] {
        let tag = if with_ovf { "lowscale_ovf1" } else { "lowscale_ovf0" };
        let fix = build_synthetic_v2_fixture_with_experts(
            tag,
            e_cnt,
            d_exp,
            d_lat,
            |e, w1_c, w1_s, w2_c, w2_s| {
                w1_s.fill(2);
                w2_s.fill(2);
                if e == 0 {
                    // Live channels 0 and 32 (blocks 0 and 1).
                    w1_s[0] = 0;
                    w1_c[0] = 0x01; // j=0, k=0: code=1, scale=0 -> 2^-128
                    w1_s[32 * rs1] = 2;
                    w1_c[32 * rb1] = 0x02; // j=32, k=0: code=2, scale=2 -> 2^-125

                    // w2 row n=0: SINGLE nonzero at j=0 with scale=0, rest stale 127.
                    for b in 0..rs2 {
                        w2_s[b] = if b == 0 { 0 } else { 127 };
                    }
                    w2_c[0] = 0x01; // n=0, j=0: code=1, scale=0 -> 2^-128
                    // Also make j=32 live in w2 on row n=1.
                    w2_c[rb2 + 16] = 0x04; // n=1, j=32: code=4
                    if with_ovf {
                        w2_s[rs2] = 11; // n=1, blk 0: scale=11
                        w2_s[rs2 + 1] = 0; // n=1, blk 1: scale=0 -> d=-6 overflow!
                        w2_c[rb2] = 0x02; // n=1, j=0: code=2, scale=11
                    } else {
                        w2_s[rs2 + 1] = 2; // n=1, blk 1: scale=2 (normal low scale)
                    }
                } else {
                    // e=1: normal-flagged scale=2 everywhere, live channel j=0 with code=2.
                    w1_c[0] = 0x02; // 1.0 * 2^-125
                    w2_c[0] = 0x02; // 1.0 * 2^-125
                }
            },
        );
        let scan = scan_moe_live_weights_with_threads(&fix.base_plan, &fix.block, &fix.store, 2).unwrap();
        assert!(scan.experts[1].w1_scales_normal && scan.experts[1].w2_scales_normal);
        let raw_ovf: u32 = scan.experts.iter().map(|e| e.w2_ovf_entries).sum();
        assert_eq!(raw_ovf, if with_ovf { 1 } else { 0 });

        let packed_plan = V2Fp8WeightsPlan::from_scan(&fix.base_plan, &scan).unwrap();
        let expanded_plan = packed_plan.expanded().unwrap();
        for (expanded, v2_plan) in [(false, &packed_plan), (true, &expanded_plan)] {
            assert_eq!(v2_plan.has_ovf, with_ovf);
            assert_eq!(v2_plan.w2_ovf_entries, 1);

            let total = v2_plan.total_bytes;
            let base = Arena::hbm(0x1001_6000_0000_0000, total.next_multiple_of(4096))
                .unwrap()
                .backing()
                .subspan(0, total)
                .unwrap();
            let mut hbm = vec![0u8; total as usize];
            let limiter = V2BatchLimiter::for_threads(2);
            let limiter_ref = &limiter;
            direct_load::packing::run_with_chunk(
                2,
                64 << 10,
                |link| {
                    link.pool(|pool| {
                        enqueue_moe_block_weights_v2_with_pool(
                            pool, base, v2_plan, &scan, &fix.block, &fix.store, limiter_ref, false, [false; 2],
                        )?;
                        Ok(())
                    })
                },
                |piece, bytes| {
                    let off = (piece.part.address() - base.address()) as usize;
                    hbm[off..off + bytes.len()].copy_from_slice(bytes);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(limiter.live_batches(), 0);

            // Verify R2 scales in HBM: e=0 row 0 (scale=0) and e=1 row 0 (scale=2) BOTH
            // must have BF16 R2 = 0x0080 (2^-126), never 0x0000!
            let r2_off = v2_plan.w2_r2_scale.offset as usize;
            let r2_e0_n0 = u16::from_le_bytes([hbm[r2_off], hbm[r2_off + 1]]);
            let r2_e1_n0 = u16::from_le_bytes([
                hbm[r2_off + 256 * 2],
                hbm[r2_off + 256 * 2 + 1],
            ]);
            assert_eq!(r2_e0_n0, 0x0080, "expanded={expanded} ovf={with_ovf} e=0 scale=0 R2");
            assert_eq!(r2_e1_n0, 0x0080, "expanded={expanded} ovf={with_ovf} e=1 scale=2 R2");

            // Verify w2_ovf_meta/w2_ovf_w (real vs dummy):
            let ovf_meta_off = v2_plan.w2_ovf_meta.offset as usize;
            let ovf_w_off = v2_plan.w2_ovf_w.offset as usize;
            let local_n = i32::from_le_bytes(hbm[ovf_meta_off..ovf_meta_off + 4].try_into().unwrap());
            if with_ovf {
                assert_eq!(local_n, 1, "expanded={expanded} real overflow must target local_n=1");
                // In e=0, block 0 has 1 live col (j=0 -> aligned 4 cols: 0..4), block 1 has
                // j=32 -> c_live = 4! Its value is code=4 (2.0) * scale=0 (2^-127) = 2^-126.
                let w_c4 = f32::from_le_bytes(
                    hbm[ovf_w_off + 4 * 4..ovf_w_off + 5 * 4].try_into().unwrap(),
                );
                assert_eq!(
                    w_c4.to_bits(),
                    mxfp4_value_f32(4, 0).to_bits(),
                    "expanded={expanded} overflow FP32 residual mismatch"
                );
            } else {
                assert_eq!(local_n, 0, "expanded={expanded} dummy overflow meta must be zero");
                assert!(
                    hbm[ovf_w_off..ovf_w_off + 64 * 4].iter().all(|&b| b == 0),
                    "expanded={expanded} dummy overflow weights must be zero"
                );
            }

            if let V2Matrices::Expanded { w1, w2 } = v2_plan.matrices {
                let moe = match fix.block.ffn.as_ref().unwrap() {
                    FfnSpec::ShortcutMoe(m) => m,
                    _ => unreachable!(),
                };
                let w2_off = w2.offset as usize;
                let got_e0 = crate::fp8::e4m3_to_f32(hbm[w2_off])
                    * f32::from_bits(u32::from(r2_e0_n0) << 16);
                let raw_e0 = fix.store.tensor_bytes(&moe.experts.w2_weight_name(0)).unwrap().unwrap();
                let c0 = extract_mxfp4_nibble(raw_e0, 0, NibbleOrder::Interleaved);
                assert_eq!(got_e0.to_bits(), mxfp4_value_f32(c0, 0).to_bits());

                let got_e1 = crate::fp8::e4m3_to_f32(hbm[w2_off + 256 * 256])
                    * f32::from_bits(u32::from(r2_e1_n0) << 16);
                assert_eq!(got_e1.to_bits(), 2f32.powi(-125).to_bits());

                let w1_off = w1.offset as usize;
                let r1_off = v2_plan.w1_r1_scale.offset as usize;
                let r1_e0 = u16::from_le_bytes([hbm[r1_off], hbm[r1_off + 1]]);
                let r1_e1 = u16::from_le_bytes([hbm[r1_off + 256 * 2], hbm[r1_off + 256 * 2 + 1]]);
                assert_eq!(r1_e0, 0x0080);
                assert_eq!(r1_e1, 0x0080);
                let got_w1_e0 = crate::fp8::e4m3_to_f32(hbm[w1_off])
                    * f32::from_bits(u32::from(r1_e0) << 16);
                let got_w1_e1 = crate::fp8::e4m3_to_f32(hbm[w1_off + 256 * 256])
                    * f32::from_bits(u32::from(r1_e1) << 16);
                assert_eq!(got_w1_e0.to_bits(), 0x0020_0000u32);
                assert_eq!(got_w1_e1.to_bits(), 2f32.powi(-125).to_bits());
            } else if let V2Matrices::Packed {
                w1_codes_lo,
                w1_dshifts,
                w2_codes_lo,
                w2_codes_hi,
                w2_dshifts,
                ..
            } = v2_plan.matrices
            {
                const LUT: [u8; 16] = [
                    0, 0x58, 0x60, 0x64, 0x68, 0x6c, 0x70, 0x74,
                    0, 0xd8, 0xe0, 0xe4, 0xe8, 0xec, 0xf0, 0xf4,
                ];
                let r1_off = v2_plan.w1_r1_scale.offset as usize;
                let r1_e0 = u16::from_le_bytes([hbm[r1_off], hbm[r1_off + 1]]);
                let r1_e1 = u16::from_le_bytes([hbm[r1_off + 256 * 2], hbm[r1_off + 256 * 2 + 1]]);
                assert_eq!(r1_e0, 0x0080);
                assert_eq!(r1_e1, 0x0080);
                let c_w1_e0 = hbm[w1_codes_lo.offset as usize] & 0x0F;
                let ds_w1_e0 = hbm[w1_dshifts.offset as usize];
                let got_w1_e0 = crate::fp8::e4m3_to_f32(LUT[c_w1_e0 as usize].saturating_sub(ds_w1_e0))
                    * f32::from_bits(u32::from(r1_e0) << 16);
                assert_eq!(got_w1_e0.to_bits(), 0x0020_0000u32);
                let c_w1_e1 = hbm[w1_codes_lo.offset as usize + 256 * 128] & 0x0F;
                let ds_w1_e1 = hbm[w1_dshifts.offset as usize + 256 * 8];
                let got_w1_e1 = crate::fp8::e4m3_to_f32(LUT[c_w1_e1 as usize].saturating_sub(ds_w1_e1))
                    * f32::from_bits(u32::from(r1_e1) << 16);
                assert_eq!(got_w1_e1.to_bits(), 2f32.powi(-125).to_bits());
                let c_w2_e0 = hbm[w2_codes_lo.offset as usize] & 0x0F;
                let ds_w2_e0 = hbm[w2_dshifts.offset as usize];
                let got_w2_e0 = crate::fp8::e4m3_to_f32(LUT[c_w2_e0 as usize].saturating_sub(ds_w2_e0))
                    * f32::from_bits(u32::from(r2_e0_n0) << 16);
                assert_eq!(got_w2_e0.to_bits(), 0x0020_0000u32);
                let c_w2_e1 = hbm[w2_codes_hi.offset as usize] & 0x0F;
                let ds_w2_e1 = hbm[w2_dshifts.offset as usize + 256 * 16];
                let got_w2_e1 = crate::fp8::e4m3_to_f32(LUT[c_w2_e1 as usize].saturating_sub(ds_w2_e1))
                    * f32::from_bits(u32::from(r2_e1_n0) << 16);
                assert_eq!(got_w2_e1.to_bits(), 2f32.powi(-125).to_bits());
            }
        }
    }
}

/// An expert whose every output has the same hidden channel below the range of its row is loaded with one pair
/// per 128 outputs, in the records the plan already holds, and the same bytes on both ways of loading.
#[test]
fn grouped_w2_corrections_fill_the_planned_tables_on_every_way_of_loading() {
    use g2cf_exec::arena::Arena;
    let (e_cnt, d_exp, d_lat) = (4usize, 512usize, 256usize);
    let (rb1, rb2, rs2) = (d_lat / 2, d_exp / 2, d_exp / 32);
    let fix = build_synthetic_v2_fixture_with_experts("grouped", e_cnt, d_exp, d_lat, |e, w1_c, w1_s, w2_c, w2_s| {
        w1_s.fill(120);
        w2_s.fill(120);
        for j in [0usize, 64, 65] {
            w1_c[j * rb1] = 0x02;
        }
        for n in 0..d_lat {
            w2_c[n * rb2] = 0x02; // (channel 0, the row's own range)
            w2_c[n * rb2 + 32] = if e == 2 || n % 32 == 5 { 0x33 } else { 0x0b }; // (channels 64 and 65, or 64 alone)
            if e == 1 || e == 2 {
                w2_s[n * rs2 + 2] = 100;
            }
        }
    });
    let scan = scan_moe_live_weights_with_threads(&fix.base_plan, &fix.block, &fix.store, 2).unwrap();
    let packed = V2Fp8WeightsPlan::from_scan(&fix.base_plan, &scan).unwrap();
    for plan in [&packed, &packed.expanded().unwrap()] {
        assert_eq!(plan.w2_ovf_entries, 2 * 256);
        let mut sync = vec![0u8; plan.total_bytes as usize];
        let (stats, _) = emit_moe_block_weights_v2(plan, &scan, &fix.block, &fix.store, plan.total_bytes, 2, |_, at, bytes| {
            sync[at as usize..at as usize + bytes.len()].copy_from_slice(&bytes);
            Ok(())
        })
        .unwrap();
        // Expert 2 reads two channels for each output and keeps its entries.
        assert_eq!((stats.w2_ovf_entries, stats.w2_grouped_pairs, stats.w2_grouped_rows), (512, 2, 2 * 124));

        let base = Arena::hbm(0x1001_6000_0000_0000, plan.total_bytes.next_multiple_of(4096)).unwrap().backing().subspan(0, plan.total_bytes).unwrap();
        let mut hbm = vec![0u8; plan.total_bytes as usize];
        let limiter = V2BatchLimiter::for_threads(2);
        direct_load::packing::run_with_chunk(
            2,
            64 << 10,
            |link| {
                link.pool(|pool| {
                    let (s, _) = enqueue_moe_block_weights_v2_with_pool(pool, base, plan, &scan, &fix.block, &fix.store, &limiter, false, [false; 2])?;
                    assert_eq!((s.w2_grouped_pairs, s.w2_grouped_rows), (2, 2 * 124));
                    Ok(())
                })
            },
            |piece, bytes| {
                let off = (piece.part.address() - base.address()) as usize;
                hbm[off..off + bytes.len()].copy_from_slice(bytes);
                Ok(())
            },
        )
        .unwrap();
        let words = |slice: SpanSlice| -> Vec<i32> {
            let range = slice.offset as usize..(slice.offset + slice.bytes) as usize;
            assert_eq!(sync[range.clone()], hbm[range.clone()]);
            hbm[range].chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect()
        };
        let (idx, meta, w) = (words(plan.w2_ovf_idx), words(plan.w2_ovf_meta), words(plan.w2_ovf_w));
        // {start, count} are those of the single entries, so the plan, its digest and the census stay as they were.
        assert_eq!(idx, [0, 0, 0, 0, 0, 128, 128, 128, 256, 128, 384, 128, 0, 0, 0, 0]);
        for start in [0usize, 128] {
            let lane = !meta[4 * start];
            assert_eq!(meta[4 * start..4 * start + 8], [!lane, 0, 0, 6, !lane, 0, 0, 0]);
            let pair = &w[64 * start..64 * (start + 2)];
            for (n, &bits) in pair.iter().enumerate() {
                assert_eq!(f32::from_bits(bits as u32), if n % 32 == 5 { 0.0 } else { -1.5 * 2f32.powi(-27) }, "{n}");
            }
            assert_eq!([2, 3, 4, 5].map(|p| meta[4 * (start + p)]), [5, 37, 69, 101]);
            assert!(meta[4 * (start + 6)..4 * (start + 128)].iter().all(|&m| m == 0));
        }
        assert!((256..512).all(|p| meta[4 * p] == (p % 128) as i32));
    }
}

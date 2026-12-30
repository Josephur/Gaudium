//! Tests of the attention steps and of the exact selection.

use super::*;
use crate::engine::direct_order;
use crate::engine::direct_graph::CORES;
use crate::engine::nemochonk::spec::{DsaConfig, DsaSharing, IndexerCacheFormat, KvCacheFormat};
use g2cf_exec::arena::Span;
use g2cf_exec::packets::dag::Operation;
use crate::engine::direct_graph::Take;
use crate::engine::nemochonk::spec::NemoChonkSpec;
use g2cf_exec::arena::Arena;

fn mini_dsa_cfg(h_idx: u64, sharing: Option<Vec<DsaSharing>>) -> DsaConfig {
    DsaConfig {
        topk: 2048,
        n_heads: h_idx,
        head_dim: 128,
        norm_eps: 1e-6,
        fp8_indexer: true,
        fp8_kv_cache: true,
        sharing,
    }
}

#[test]
fn ukey_ordering_handles_signed_zero_nan_inf_and_mask() {
    let vals = [
        (f32::NEG_INFINITY, false), // masked -> 0
        (f32::NAN, true),           // valid NaN -> 1
        (f32::NEG_INFINITY, true),
        (-100.0, true),
        (-1.5, true),
        (-1e-30, true),
        (0.0, true),
        (1e-30, true),
        (1.5, true),
        (100.0, true),
        (f32::INFINITY, true),
    ];
    assert_eq!(encode_ukey(-0.0, true), encode_ukey(0.0, true));
    let keys: Vec<u32> = vals.iter().map(|&(v, ok)| encode_ukey(v, ok)).collect();
    for w in keys.windows(2) {
        assert!(w[0] < w[1], "ukey ordering violated: {:#x} >= {:#x}", w[0], w[1]);
    }
}

#[test]
fn ue8m0_240_exact_boundaries() {
    assert_eq!(ue8m0_240(&[240.0]), (1.0, 1.0));
    assert_eq!(ue8m0_240(&[f32::from_bits(240.0f32.to_bits() + 1)]), (2.0, 0.5));
    assert_eq!(ue8m0_240(&[120.0]), (0.5, 2.0));
    assert_eq!(ue8m0_240(&[1.0]), (1.0 / 128.0, 128.0));
    assert_eq!(ue8m0_240(&[0.0, -0.0]), (1.0, 0.0));
}

#[test]
fn two_stage_1m_matches_global_exact_with_ties_and_needles() {
    const TOTAL: usize = 1_048_576;
    const P_POS: usize = 1_048_555;
    let mut seed = 0x1234_5678_u64;
    let mut ukeys = vec![0u32; TOTAL];
    let tie = encode_ukey(2.5, true);
    for (j, slot) in ukeys.iter_mut().enumerate() {
        if j > P_POS {
            *slot = 0;
        } else if matches!(j, 17 | 524_288 | 1_048_550) {
            *slot = encode_ukey(1000.0 + (j & 255) as f32, true);
        } else if j % 480 == 0 {
            *slot = tie;
        } else {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let s = ((seed >> 33) as f32 / (u32::MAX as f32)) * 10.0 - 8.0; // mostly negative
            *slot = encode_ukey(s, true);
        }
    }
    let s1 = topk_single_stage(&ukeys, P_POS + 1, 2048);
    let s2 = topk_two_stage(&ukeys, P_POS + 1, 2048, DSA_STAGE1_CHUNK as usize);
    assert_eq!(s1, s2);
    assert!(s2.contains(&17));
    assert!(s2.contains(&524_288));
    assert!(s2.contains(&1_048_550));
    assert!(s2.windows(2).all(|w| w[0] < w[1]));
}

#[test]
fn dsa_lowers_8k_128k_1m_fp8_and_bf16_for_nano_and_flash() {
    for (dim, q_heads, idx_heads) in [(3072u32, 16u32, 4u32), (5632, 32, 8)] {
        for (kv_fmt, idx_fmt, active, rows) in [
            (KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128, 8192u32, 1u32),
            (KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128, 49_152, 16),
            (KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128, 100_096, 1),
            (KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128, 131_072, 1),
            (KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128, 1_048_576, 1),
            (KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128, 1_048_576, 16),
            (KvCacheFormat::Bf16, IndexerCacheFormat::Bf16, 8192, 1),
        ] {
            let geom = DsaGeometry {
                dim,
                q_heads,
                kv_heads: 1,
                head_dim: 256,
                idx_heads,
                idx_head_dim: 128,
                topk: 2048,
                idx_norm_eps: 1e-6,
                attn_scale: 0.0625,
                idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
                kv_format: kv_fmt,
                indexer_format: idx_fmt,
                max_context: 1_048_576,
                even_batches: false,
                decode_idx_fastpath: false,
                dsa_dense_short: false,
                dsa_fp8_mme: false,
                dsa_fp8_mme_decode: false,
                dsa_contig_kv: false,
            };
            let est = DsaCostEstimate::estimate(geom, active, rows, rows > 1);
            assert!(est.total_hbm_bytes > 0 && est.est_us_per_token_per_layer > 0.0);

            let arena = Arena::hbm(0x1001_6000_8000_0000, 2u64 << 30).unwrap();
            let mut t = Take {
                from: arena.backing(),
                used: 0,
            };
            let x = t.take(dim, rows, 2).unwrap();
            let ln_w = t.take(dim, 1, 2).unwrap();
            let ln_b = t.take(dim, 1, 2).unwrap();
            let ln_y = t.take(dim, rows, 2).unwrap();
            let _ = lower_layernorm(geom, rows, x, ln_w, ln_b, ln_y).unwrap();

            let q_raw = t.take(128 * idx_heads, rows, 2).unwrap();
            let k_raw = t.take(128, rows, 2).unwrap();
            let w_raw = t.take(128, rows, 2).unwrap();
            let kn_w = t.take(128, 1, 2).unwrap();
            let kn_b = t.take(128, 1, 2).unwrap();
            let cur = t.take(1, 1, 4).unwrap();
            let idx_el = if geom.is_fp8_indexer() { 1 } else { 2 };
            let kv_el = if geom.is_fp8_kv() { 1 } else { 2 };
            let q_idx = t.take(128, idx_heads * rows, idx_el).unwrap();
            let w_eff = t.take(64, rows, 4).unwrap();
            let idx_kc = t.take(128, active, idx_el).unwrap();
            let idx_ks = geom
                .is_fp8_indexer()
                .then(|| t.take(active, 1, 4).unwrap());
            let _ = lower_idx_prep(
                geom, rows, 128, active, 0, q_raw, k_raw, w_raw, kn_w, kn_b, cur, q_idx,
                w_eff, idx_kc, idx_ks,
            )
            .unwrap();

            let k_cache = t.take(256, active, kv_el).unwrap();
            let v_cache = t.take(256, active, kv_el).unwrap();
            let kv_scale = geom.is_fp8_kv().then(|| t.take(4, active, 4).unwrap());
            let cache = DsaLayerCache {
                k_cache,
                v_cache,
                kv_scale,
                idx_k_cache: Some(idx_kc),
                idx_k_scale: idx_ks,
                max_len: active,
            };
            let two_stage = DsaGeometry::uses_two_stage(active)
                || (active > DSA_STAGE1_CHUNK && rows > 1);
            let nch = DsaGeometry::stage1_chunks(active);
            let chunks_batch = if two_stage {
                default_chunks_batch(rows, nch)
            } else {
                1
            };
            let batch_k = if two_stage {
                chunks_batch * DSA_STAGE1_CHUNK
            } else {
                active.min(DSA_STAGE1_CHUNK)
            };
            let raw_bf16 = geom.is_fp8_indexer() && (rows > 1 || two_stage);
            let raw_el = if raw_bf16 { 2 } else { 4 };
            let ukey_k = if two_stage { batch_k } else { active };
            let bm1_groups = if two_stage {
                bitmap_groups(DSA_STAGE1_CHUNK) * chunks_batch
            } else {
                bitmap_groups(active)
            };
            let work = DsaIndexerWork {
                chunks_batch,
                raw: t.take(batch_k, idx_heads * rows, raw_el).unwrap(),
                raw_alt: None,
                ukey: t.take(ukey_k, rows, 4).unwrap(),
                bm1: t.take(64, bm1_groups * rows, 4).unwrap(),
                cand_ukey: two_stage.then(|| t.take(2048, nch * rows, 4).unwrap()),
                cand_pos: two_stage.then(|| t.take(2048, nch * rows, 4).unwrap()),
                bm2: two_stage
                    .then(|| t.take(64, bitmap_groups(nch * 2048) * rows, 4).unwrap()),
            };
            let out_pos = t.take(2048, rows, 4).unwrap();
            let idx_steps = lower_indexer_scan(
                geom, rows, active, 0, raw_bf16, q_idx, w_eff, &cache, cur, &work, out_pos,
            )
            .unwrap();
            assert!(!idx_steps.is_empty());
            let mut idx_reuse = vec![work.raw, work.ukey, work.bm1];
            if let (Some(cu), Some(cp)) = (work.cand_ukey, work.cand_pos) {
                idx_reuse.push(cu);
                idx_reuse.push(cp);
            }
            check_dag_host(
                &idx_steps,
                arena.backing(),
                &idx_reuse,
                true,
                &format!("idx dim={dim} active={active} T={rows}"),
            );

            let q = t.take(256, q_heads * rows, 2).unwrap();
            let ki = t.take(256, rows, 2).unwrap();
            let vi = t.take(256, rows, 2).unwrap();
            let kg = t.take(256, 2048 * rows, 2).unwrap();
            let vg = t.take(256, 2048 * rows, 2).unwrap();
            let scores = t.take(2048, q_heads * rows, 4).unwrap();
            let p = t.take(2048, q_heads * rows, 2).unwrap();
            let stats = t.take(64, 2 * q_heads * rows, 4).unwrap();
            let ao_part = t.take(256, q_heads * rows, 4).unwrap();
            let ao = t.take(256 * q_heads, rows, 2).unwrap();
            let attn_steps = lower_sparse_attention(
                geom, rows, 0, q, ki, vi, &cache, cur, out_pos, kg, vg, scores, p, stats,
                ao_part, ao,
            )
            .unwrap();
            assert_eq!(attn_steps.len(), 4 + 2 * rows as usize);
            let attn_reuse: Vec<Span> =
                [Some(k_cache), Some(v_cache), kv_scale].into_iter().flatten().collect();
            check_dag_host(
                &attn_steps,
                arena.backing(),
                &attn_reuse,
                false,
                &format!("attn dim={dim} active={active} T={rows}"),
            );
        }
    }
}

fn check_dag_host(
    steps: &[DsaStep],
    backing: Span,
    reuse: &[Span],
    chained: bool,
    tag: &str,
) {
    use crate::engine::direct_abi::host_kernel;
    use g2cf_exec::{
        packets::dag::{Dag, Node},
        tpc::{Cache, KERNEL_BYTES},
    };
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let mut slots: std::collections::BTreeMap<&str, usize> = std::collections::BTreeMap::new();
    let mut nodes = Vec::with_capacity(steps.len());
    for (i, s) in steps.iter().enumerate() {
        let op = match s {
            DsaStep::Product(op) => op.clone(),
            DsaStep::Kernel(p, tensors, scalars) => {
                let next = slots.len();
                let slot = *slots.entry(p.file).or_insert(next);
                let k = host_kernel(p.spec, None, None).unwrap();
                let win = code
                    .subspan(slot as u64 * KERNEL_BYTES, KERNEL_BYTES)
                    .unwrap();
                let launch = k
                    .launch(&[backing, code], win, tensors, scalars, p.space, Cache::Prefetch)
                    .unwrap();
                Operation::Tpc(launch)
            }
        };
        nodes.push(Node {
            op,
            after: if chained {
                i.checked_sub(1).into_iter().collect()
            } else {
                vec![]
            },
        });
    }
    let nodes = Dag::with_tiled_reuse(nodes, &[backing], reuse)
        .unwrap_or_else(|e| panic!("{tag}: with_tiled_reuse failed: {e:?}"));
    let pages = Dag::tiled_window_pages(&nodes, reuse, 128)
        .unwrap_or_else(|e| panic!("{tag}: tiled_window_pages failed: {e:?}"));
    assert!(pages > 0, "{tag}: zero command pages");
}

#[test]
fn sharing_plan_handles_full_and_shared_blocks() {
    let params = r#"{
          "dim": 512, "n_layers": 4, "head_dim": 256, "hidden_dim": 1024,
          "n_heads": 8, "n_kv_heads": 1, "rope_theta": 10000.0, "norm_eps": 1e-5,
          "vocab_size": 1024, "max_position_embeddings": 1048576,
          "tied_embeddings": false,
          "ragged_attention": null, "nope": "nope", "softmax_tanh_gating": null,
          "llama_4_scaling": null, "q_lora_rank": null, "qk_rope_head_dim": null,
          "qk_nope_head_dim": null, "kv_lora_rank": null, "v_head_dim": null,
          "ssmax_scaling": false, "lerope": false, "yarn": null, "kv_sharing": null,
          "layer_naming_convention": "megatron", "ffn_type": "squared_relu",
          "squared_relu_tanh_clamp_scale": 16.0, "unemb_logits_in_fp32": true,
          "hybrid_layer_pattern": "M***",
          "gdp": {
            "n_qk_heads": 8, "n_v_heads": 8, "qk_head_dim": 128, "v_head_dim": 64,
            "conv_kernel_size": 4, "output_gate": "mamba2", "num_householder": 3,
            "decay": {"activation": "softplus", "lower_bound": null}
          },
          "dsa": {
            "topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0,
            "match_nope": true, "ssmax_scaling": false, "norm_eps": 1e-6,
            "sharing": "off,full,shared,full", "fp8_indexer": true, "fp8_kv_cache": true
          },
          "moe": {
            "expert_parallel": 1, "expert_model_parallel": 1,
            "route_every_n": 1, "first_k_dense_replace": 0, "num_experts": 8,
            "num_experts_per_tok": 2, "num_expert_groups": 1, "num_expert_groups_per_tok": 1,
            "routed_scale": 3.16, "expert_hidden_dim": 256, "num_shared_experts": 1,
            "expert_latent_dim": 128, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true,
            "experts_fake_quant": "mxfp4", "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": true, "router_bias_space": "score"
          },
          "residual": {
            "residual_discount": null,
            "wide_residual": {
              "num_residuals": 3, "wide_embedding": false, "write_init_scale": 0.1,
              "retention": {"init": 0.99, "max_forget": 0.1}
            }
          },
          "converted": {
            "PackMxfp4RoutedExperts": true
          }
        }"#;
    let spec = NemoChonkSpec::from_params_json(params).unwrap();
    let plan = resolve_sharing_plan(&spec).unwrap();
    assert_eq!(
        plan,
        vec![
            DsaSharingRole::Full { block_idx: 1 },
            DsaSharingRole::Shared {
                block_idx: 2,
                source_block_idx: 1
            },
            DsaSharingRole::Full { block_idx: 3 },
        ]
    );
    let geom = DsaGeometry::from_spec(
        &spec,
        &mini_dsa_cfg(4, None),
        KvCacheFormat::Fp8Group128F32Scale,
        IndexerCacheFormat::Fp8Group128,
    )
    .unwrap();
    assert_eq!(geom.q_heads, 8);
}

#[test]
fn idx_pack_rejects_non_64_aligned_topk() {
    let arena = Arena::hbm(0x1001_6000_8000_0000, 64 << 20).unwrap();
    let mut t = Take {
        from: arena.backing(),
        used: 0,
    };
    let cur = t.take(1, 1, 4).unwrap();
    let bm0 = t.take(64, 4, 4).unwrap();
    let out64 = t.take(64, 1, 4).unwrap();
    let out32 = t.take(32, 1, 4).unwrap();
    assert!(lower_idx_pack0(0, 1, 4, 0, 1, bm0, cur, out64).is_err());
    assert!(lower_idx_pack0(32, 1, 4, 0, 1, bm0, cur, out32).is_err());
    assert!(lower_idx_pack0(64, 1, 4, 0, 1, bm0, cur, out64).is_ok());

    let bm1 = t.take(64, 16, 4).unwrap();
    let uk1 = t.take(32768, 1, 4).unwrap();
    let cu = t.take(2048, 32, 4).unwrap();
    let cp = t.take(2048, 32, 4).unwrap();
    assert!(lower_idx_pack1(32, 1, 16, 1, 32, 0, 0, 32768, 32768, 1, bm1, uk1, cur, cu, cp).is_err());
    assert!(lower_idx_pack1(2048, 1, 16, 1, 32, 0, 0, 32768, 32768, 3, bm1, uk1, cur, cu, cp).is_ok());

    let bm2 = t.take(64, 32, 4).unwrap();
    let cp2 = t.take(65536, 1, 4).unwrap();
    let out2k = t.take(2048, 1, 4).unwrap();
    assert!(lower_idx_pack2(100, 1, 32, 65536, 0, 1, bm2, cp2, cur, out2k).is_err());
    assert!(lower_idx_pack2(2048, 1, 32, 65536, 0, 8, bm2, cp2, cur, out2k).is_ok());
}

#[test]
fn sram_stream_arena_fits_46m_and_passes_dag_reuse_for_8k_128k_1m() {
    use crate::engine::direct_abi::host_kernel;
    use g2cf_exec::arena::{SCAL_BARRIER_BYTES, SRAM_BYTES};
    use g2cf_exec::packets::dag::{Dag, Node};
    use g2cf_exec::tpc::{Cache, KERNEL_BYTES};

    // Test against the tighter open_stock_sram usable size (SRAM_BYTES - 2 KiB barrier).
    let sram_full = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES).unwrap();
    let sram_arena_span = sram_full.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();
    let hbm_arena = Arena::hbm(0x1001_6000_8000_0000, 1u64 << 30).unwrap();
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES).unwrap();
    let buffers = [hbm_arena.backing(), sram_full.backing()];
    let owned = [hbm_arena.backing(), sram_full.backing(), code.backing()];
    let mut t = Take { from: hbm_arena.backing(), used: 0 };
    let k_cache = t.take(128, DSA_MAX_CONTEXT, 1).unwrap();
    let k_scale = t.take(1, DSA_MAX_CONTEXT, 4).unwrap();
    let kv_k = t.take(256, 1024, 1).unwrap();
    let kv_v = t.take(256, 1024, 1).unwrap();
    let kv_s = t.take(4, 1024, 4).unwrap();
    let q_hbm = t.take(128 * 8, 384, 1).unwrap();
    let w_eff = t.take(64, 384, 4).unwrap();
    let cursor = t.take(1, 1, 4).unwrap();
    let out_pos = t.take(2048, 384, 4).unwrap();
    let cache = DsaLayerCache {
        max_len: DSA_MAX_CONTEXT,
        k_cache: kv_k,
        v_cache: kv_v,
        kv_scale: Some(kv_s),
        idx_k_cache: Some(k_cache),
        idx_k_scale: Some(k_scale),
    };

    for (idx_heads, q_heads) in [(4u32, 16u32), (8, 32)] {
        let geom = DsaGeometry {
            dim: 3072,
            q_heads,
            kv_heads: 1,
            head_dim: 256,
            idx_heads,
            idx_head_dim: 128,
            topk: 2048,
            idx_norm_eps: 1e-6,
            attn_scale: 1.0 / 16.0,
            idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
            kv_format: KvCacheFormat::Fp8Group128F32Scale,
            indexer_format: IndexerCacheFormat::Fp8Group128,
            max_context: DSA_MAX_CONTEXT,
            even_batches: false,
            decode_idx_fastpath: false,
            dsa_dense_short: false,
            dsa_fp8_mme: false,
            dsa_fp8_mme_decode: false,
            dsa_contig_kv: false,
        };
        let max_panel = DsaSramStreamPlan::max_panel_rows(geom);
        if idx_heads == 4 {
            assert_eq!(max_panel, 384, "H_idx=4 must fit 384-row panels inside 46 MiB SRAM");
        } else {
            assert_eq!(max_panel, 256, "H_idx=8 must stay at 256-row panels inside 46 MiB SRAM");
        }
        let mut widths = vec![1u32, 4, 16, 64, 256];
        if max_panel > 256 {
            widths.push(max_panel);
        }
        for &rows in &widths {
            let plan = DsaSramStreamPlan::bind(sram_arena_span, geom, rows).unwrap();
            assert!(plan.used_bytes <= DSA_SRAM_ARENA_BYTES);
            // Verify all 12 spans are 256-byte aligned and pairwise disjoint.
            let spans = [
                plan.q_sram, plan.raw_sram[0], plan.raw_sram[1], plan.tile_uk,
                plan.pool_uk, plan.pool_pos, plan.buf_uk, plan.buf_pos,
                plan.pass_bm, plan.merge_bm, plan.pass_cnt, plan.meta,
            ];
            for (i, a) in spans.iter().enumerate() {
                assert_eq!(a.address() % 256, 0);
                for b in &spans[i + 1..] {
                    assert!(a.address() + a.bytes() <= b.address() || b.address() + b.bytes() <= a.address());
                }
            }
            for &active in &[8_192u32, 131_072, 1_048_576] {
                let q_sub = q_hbm.subspan(0, u64::from(rows * idx_heads) * 128).unwrap();
                let w_sub = w_eff.subspan(0, u64::from(rows) * 64 * 4).unwrap();
                let o_sub = out_pos.subspan(0, u64::from(rows) * 2048 * 4).unwrap();
                let steps = lower_indexer_sram_stream(
                    geom, active, 0, q_sub, w_sub, &cache, cursor, &plan, o_sub,
                )
                .unwrap();
                let preds = dsa_dag_predecessors(&steps, &[]).unwrap();
                // Verify tile 1's MME (node 4) has NO dependency on tile 0's TPC nodes (1,2,3) -> true ping-pong overlap!
                if active >= 8_192 {
                    assert!(preds[4].iter().all(|&p| p == 0), "MME(1) should not stall on TPC(0): {:?}", preds[4]);
                }
                let mut staged = std::collections::BTreeMap::new();
                let mut next_k = 0u64;
                let mut nodes = Vec::with_capacity(steps.len());
                for (i, s) in steps.iter().enumerate() {
                    let op = match s {
                        DsaStep::Product(op) => op.clone(),
                        DsaStep::Kernel(p, args, sc) => {
                            let (code_span, auth) = staged.entry(p.file).or_insert_with(|| {
                                let sp = code.backing().subspan(next_k, KERNEL_BYTES).unwrap();
                                next_k += KERNEL_BYTES;
                                let auth = host_kernel(p.spec, None, None).unwrap();
                                (sp, auth)
                            });
                            let k = auth
                                .launch(&owned, *code_span, args, sc, p.space, Cache::Prefetch)
                                .unwrap();
                            Operation::Tpc(k)
                        }
                    };
                    nodes.push(Node { op, after: preds[i].clone() });
                }
                let reuse = plan.reuse_spans(o_sub);
                let ready = Dag::with_tiled_reuse(nodes, &buffers, &reuse).unwrap_or_else(|e| {
                    panic!("h={idx_heads} rows={rows} active={active} Dag::with_tiled_reuse failed: {e:?}")
                });
                let pages = Dag::tiled_window_pages(&ready, &reuse, 128).unwrap_or_else(|e| {
                    panic!("h={idx_heads} rows={rows} active={active} tiled_window_pages failed: {e:?}")
                });
                assert!(pages > 0);
            }
        }
    }
    // Reject oversized panel_rows (both H_idx=8 > 256 and H_idx=4 > 384) or tiny SRAM arena
    let g_h8 = DsaGeometry {
        dim: 3072, q_heads: 32, kv_heads: 1, head_dim: 256, idx_heads: 8, idx_head_dim: 128,
        topk: 2048, idx_norm_eps: 1e-6, attn_scale: 0.0625, idx_weights_scale: 0.03125,
        kv_format: KvCacheFormat::Fp8Group128F32Scale, indexer_format: IndexerCacheFormat::Fp8Group128,
        max_context: DSA_MAX_CONTEXT,
        even_batches: false,
        decode_idx_fastpath: false,
        dsa_dense_short: false,
        dsa_fp8_mme: false,
        dsa_fp8_mme_decode: false,
        dsa_contig_kv: false,
    };
    assert!(DsaSramStreamPlan::bind(sram_arena_span, g_h8, 257).is_err());
    let g_h4 = DsaGeometry { idx_heads: 4, ..g_h8 };
    assert!(DsaSramStreamPlan::bind(sram_arena_span, g_h4, 384).is_ok());
    assert!(DsaSramStreamPlan::bind(sram_arena_span, g_h4, 385).is_err());
    // #1292: verify max_panel_rows MME 256-row product alignment and 46 MiB fit for all H_idx=1..=8.
    let expected = [512u32, 512, 256, 384, 256, 256, 256, 256];
    for (idx, &want) in expected.iter().enumerate() {
        let h = (idx + 1) as u32;
        let g = DsaGeometry { idx_heads: h, ..g_h8 };
        let mp = DsaSramStreamPlan::max_panel_rows(g);
        assert_eq!(mp, want, "max_panel_rows mismatch for H_idx={h}");
        assert_eq!((h * mp) % 256, 0, "H_idx={h} * panel={mp} not 256-aligned");
        assert_eq!(mp % 128, 0, "H_idx={h} panel={mp} not 128-aligned");
        let plan = DsaSramStreamPlan::bind(sram_arena_span, g, mp).unwrap();
        assert!(plan.used_bytes <= DSA_SRAM_ARENA_BYTES);
    }
}

#[test]
fn all_19_dsa_kernels_cover_exact_walked_grid_for_widths_1_to_1024() {
    use g2cf_exec::arena::{SCAL_BARRIER_BYTES, SRAM_BYTES};
    let arena = Arena::hbm(0x1001_6000_8000_0000, 16u64 << 30).unwrap();
    let sram_full = Arena::sram(SRAM_BYTES - SCAL_BARRIER_BYTES).unwrap();
    let sram = sram_full.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();
    let assert_step_grid = |step: DsaStep, want_dim0: u32, want_dim1: u32| {
        let DsaStep::Kernel(p, _, _) = step else { panic!("expected kernel step") };
        assert_eq!(p.space.grid, [want_dim0, want_dim1, 1, 1, 1], "{} grid mismatch", p.file);
        assert_eq!(p.space.base, [0; 5], "{} base must be zero", p.file);
        assert_eq!(p.space.first_tpc, 0, "{} first_tpc must be 0", p.file);
        assert!(p.space.box_size[0] >= 1 && p.space.box_size[1] >= 1);
        // Simulate exact TPC tile partitioning: every (x, y) in [0..want_dim0) x [0..want_dim1)
        // is visited once with zero OOB points.
        let mut covered0 = 0u64;
        let mut x = 0u32;
        while x < p.space.grid[0] {
            let bx = p.space.box_size[0].min(p.space.grid[0] - x);
            covered0 += u64::from(bx);
            x += bx;
        }
        assert_eq!(covered0, u64::from(want_dim0));
        let mut covered1 = 0u64;
        let mut y = 0u32;
        while y < p.space.grid[1] {
            let by = p.space.box_size[1].min(p.space.grid[1] - y);
            covered1 += u64::from(by);
            y += by;
        }
        assert_eq!(covered1, u64::from(want_dim1));
    };

    let mut seen_files = std::collections::BTreeSet::new();
    let record = |step: &DsaStep, set: &mut std::collections::BTreeSet<&'static str>| {
        if let DsaStep::Kernel(p, ..) = step {
            set.insert(p.file);
        }
    };

    for (dim, q_heads, idx_heads) in [(3072u32, 16u32, 4u32), (5632, 32, 8)] {
        let g_fp8 = DsaGeometry {
            dim, q_heads, kv_heads: 1, head_dim: 256, idx_heads, idx_head_dim: 128, topk: 2048,
            idx_norm_eps: 1e-6, attn_scale: 0.0625, idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
            kv_format: KvCacheFormat::Fp8Group128F32Scale, indexer_format: IndexerCacheFormat::Fp8Group128,
            max_context: DSA_MAX_CONTEXT,
            even_batches: false,
            decode_idx_fastpath: false,
            dsa_dense_short: false,
            dsa_fp8_mme: false,
            dsa_fp8_mme_decode: false,
            dsa_contig_kv: false,
        };
        let g_bf16 = DsaGeometry {
            kv_format: KvCacheFormat::Bf16, indexer_format: IndexerCacheFormat::Bf16, ..g_fp8
        };
        let mut t = Take { from: arena.backing(), used: 0 };
        let x = t.take(dim, 1024, 2).unwrap();
        let lnw = t.take(dim, 1, 2).unwrap();
        let lnb = t.take(dim, 1, 2).unwrap();
        let y = t.take(dim, 1024, 2).unwrap();
        let qraw = t.take(128 * idx_heads, 1024, 2).unwrap();
        let kraw = t.take(128, 1024, 2).unwrap();
        let wraw = t.take(128, 1024, 2).unwrap();
        let knw = t.take(128, 1, 2).unwrap();
        let knb = t.take(128, 1, 2).unwrap();
        let cur = t.take(1, 1, 4).unwrap();
        let q_fp8 = t.take(128, idx_heads * 1024, 1).unwrap();
        let q_bf16 = t.take(128, idx_heads * 1024, 2).unwrap();
        let weff = t.take(64, 1024, 4).unwrap();
        let ikc_fp8 = t.take(128, 8192, 1).unwrap();
        let ikc_bf16 = t.take(128, 8192, 2).unwrap();
        let iks = t.take(1, 8192, 4).unwrap();
        let raw_f32 = t.take(8192, idx_heads * 1024, 4).unwrap();
        let raw_bf16 = t.take(8192, idx_heads * 1024, 2).unwrap();
        let uk = t.take(8192, 1024, 4).unwrap();
        let bm1 = t.take(64, bitmap_groups(8192) * 1024, 4).unwrap();
        let cuk = t.take(2048, 2 * 1024, 4).unwrap();
        let cpos = t.take(2048, 2 * 1024, 4).unwrap();
        let bm2 = t.take(64, bitmap_groups(4096) * 1024, 4).unwrap();
        let opos = t.take(2048, 1024, 4).unwrap();
        let ki = t.take(256, 1024, 2).unwrap();
        let vi = t.take(256, 1024, 2).unwrap();
        let kc_fp8 = t.take(256, 8192, 1).unwrap();
        let vc_fp8 = t.take(256, 8192, 1).unwrap();
        let kvs = t.take(4, 8192, 4).unwrap();
        let kc_bf16 = t.take(256, 8192, 2).unwrap();
        let vc_bf16 = t.take(256, 8192, 2).unwrap();
        let kg = t.take(256, 2048 * 1024, 2).unwrap();
        let vg = t.take(256, 2048 * 1024, 2).unwrap();
        let sc = t.take(2048, q_heads * 1024, 4).unwrap();
        let pm = t.take(2048, q_heads * 1024, 2).unwrap();
        let st = t.take(64, 2 * q_heads * 1024, 4).unwrap();
        let aop = t.take(256, q_heads * 1024, 4).unwrap();
        let ao = t.take(256 * q_heads, 1024, 2).unwrap();

        // Exhaustive width sweep 1..=1,024!
        for rows in 1u32..=1024 {
            let r = u64::from(rows);
            let s = lower_layernorm(g_fp8, rows, x.subspan(0, u64::from(dim) * r * 2).unwrap(), lnw, lnb, y.subspan(0, u64::from(dim) * r * 2).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, 1);

            let s = lower_idx_prep(g_fp8, rows, 128, 8192, 0, qraw.subspan(0, u64::from(128 * idx_heads) * r * 2).unwrap(), kraw.subspan(0, 128 * r * 2).unwrap(), wraw.subspan(0, 128 * r * 2).unwrap(), knw, knb, cur, q_fp8.subspan(0, 128 * u64::from(idx_heads) * r).unwrap(), weff.subspan(0, 64 * r * 4).unwrap(), ikc_fp8, Some(iks)).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, 1);

            let s = lower_idx_prep(g_bf16, rows, 128, 8192, 0, qraw.subspan(0, u64::from(128 * idx_heads) * r * 2).unwrap(), kraw.subspan(0, 128 * r * 2).unwrap(), wraw.subspan(0, 128 * r * 2).unwrap(), knw, knb, cur, q_bf16.subspan(0, 128 * u64::from(idx_heads) * r * 2).unwrap(), weff.subspan(0, 64 * r * 4).unwrap(), ikc_bf16, None).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, 1);

            let s = lower_idx_score(g_fp8, rows, 8192, 0, 0, false, raw_f32.subspan(0, 8192 * u64::from(idx_heads) * r * 4).unwrap(), weff.subspan(0, 64 * r * 4).unwrap(), Some(iks), cur, uk.subspan(0, 8192 * r * 4).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, 32, rows);

            let s = lower_idx_score(g_fp8, rows, 8192, 0, 0, true, raw_bf16.subspan(0, 8192 * u64::from(idx_heads) * r * 2).unwrap(), weff.subspan(0, 64 * r * 4).unwrap(), Some(iks), cur, uk.subspan(0, 8192 * r * 4).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, 32, rows);

            let s = lower_idx_score(g_bf16, rows, 8192, 0, 0, false, raw_f32.subspan(0, 8192 * u64::from(idx_heads) * r * 4).unwrap(), weff.subspan(0, 64 * r * 4).unwrap(), None, cur, uk.subspan(0, 8192 * r * 4).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, 32, rows);

            let s = lower_idx_select(2048, rows, 8192, 1, 0, 0, 8192, 0, uk.subspan(0, 8192 * r * 4).unwrap(), cur, bm1.subspan(0, 64 * 4 * r * 4).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, 1, rows);

            let ns = (CORES / rows).max(1);
            let s = lower_idx_pack0(2048, rows, 4, 0, ns, bm1.subspan(0, 64 * 4 * r * 4).unwrap(), cur, opos.subspan(0, 2048 * r * 4).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, ns);

            let s = lower_idx_pack1(2048, rows, 4, 1, 2, 0, 0, 8192, 8192, ns, bm1.subspan(0, 64 * 4 * r * 4).unwrap(), uk.subspan(0, 8192 * r * 4).unwrap(), cur, cuk.subspan(0, 2048 * 2 * r * 4).unwrap(), cpos.subspan(0, 2048 * 2 * r * 4).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, ns, rows);

            let s = lower_idx_pack2(2048, rows, 4, 4096, 0, ns, bm2.subspan(0, 64 * 4 * r * 4).unwrap(), cpos.subspan(0, 4096 * r * 4).unwrap(), cur, opos.subspan(0, 2048 * r * 4).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, ns);

            let s = lower_kv_write(g_fp8, rows, 8192, 0, ki.subspan(0, 256 * r * 2).unwrap(), vi.subspan(0, 256 * r * 2).unwrap(), cur, kc_fp8, vc_fp8, Some(kvs)).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, 1);

            let s = lower_kv_write(g_bf16, rows, 8192, 0, ki.subspan(0, 256 * r * 2).unwrap(), vi.subspan(0, 256 * r * 2).unwrap(), cur, kc_bf16, vc_bf16, None).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, 1);

            let s = lower_gather(g_fp8, rows, 8192, ns, kc_fp8, vc_fp8, Some(kvs), opos.subspan(0, 2048 * r * 4).unwrap(), kg.subspan(0, 256 * 2048 * r * 2).unwrap(), vg.subspan(0, 256 * 2048 * r * 2).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, ns);

            let s = lower_gather(g_bf16, rows, 8192, ns, kc_bf16, vc_bf16, None, opos.subspan(0, 2048 * r * 4).unwrap(), kg.subspan(0, 256 * 2048 * r * 2).unwrap(), vg.subspan(0, 256 * 2048 * r * 2).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, rows, ns);

            let s = lower_softmax(g_fp8, rows, 0, sc.subspan(0, 2048 * u64::from(q_heads) * r * 4).unwrap(), cur, pm.subspan(0, 2048 * u64::from(q_heads) * r * 2).unwrap(), st.subspan(0, 64 * 2 * u64::from(q_heads) * r * 4).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, q_heads * rows, 1);

            let s = lower_out(g_fp8, rows, aop.subspan(0, 256 * u64::from(q_heads) * r * 4).unwrap(), st.subspan(0, 64 * 2 * u64::from(q_heads) * r * 4).unwrap(), ao.subspan(0, 256 * u64::from(q_heads) * r * 2).unwrap()).unwrap();
            record(&s, &mut seen_files); assert_step_grid(s, q_heads * rows, 1);

            if rows <= DsaSramStreamPlan::max_panel_rows(g_fp8) {
                let plan = DsaSramStreamPlan::bind(sram, g_fp8, rows).unwrap();
                let ks4 = iks.subspan(0, 4096 * 4).unwrap();
                let s = lower_idx_stream_score(g_fp8, rows, 4096, plan.s_slices, 0, 0, 3, plan.raw_sram[0], weff.subspan(0, 64 * r * 4).unwrap(), ks4, cur, plan.meta, plan.tile_uk, plan.pass_bm, plan.pass_cnt).unwrap();
                record(&s, &mut seen_files); assert_step_grid(s, plan.s_slices, rows);
                let s = lower_idx_stream_sel(2048, rows, plan.s_slices, 0, 0, 3, plan.tile_uk, plan.pass_bm, plan.pass_cnt, plan.pool_uk, cur, plan.buf_uk, plan.buf_pos, plan.meta, plan.merge_bm).unwrap();
                record(&s, &mut seen_files); assert_step_grid(s, rows.min(CORES), 1);
                let s = lower_idx_stream_pack(2048, rows, 0, 3, plan.tile_uk, plan.buf_uk, plan.buf_pos, plan.merge_bm, plan.meta, plan.pool_uk, plan.pool_pos, opos.subspan(0, 2048 * r * 4).unwrap()).unwrap();
                record(&s, &mut seen_files); assert_step_grid(s, rows, 1);
            }
        }
    }
    assert_eq!(seen_files.len(), 19, "expected all 19 DSA kernels checked, got {:?}", seen_files);
}

#[test]
fn tiled_sparse_attention_passes_dag_reuse_and_overlap_for_1_to_1024() {
    use crate::engine::direct_abi::host_kernel;
    use g2cf_exec::{
        arena::Arena,
        packets::dag::{Dag, Node},
        tpc::{Cache, KERNEL_BYTES},
    };

    let hbm_arena = Arena::hbm(0x1001_6000_8000_0000, 2u64 << 30).unwrap();
    let hbm = hbm_arena.backing();
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES).unwrap();
    let buffers = [hbm];
    let owned = [hbm, code.backing()];
    for (name, dim, q_heads, idx_heads) in [("Nano", 3072u32, 16u32, 4u32), ("Flash", 5632, 32, 8)] {
        for kv_fmt in [KvCacheFormat::Fp8Group128F32Scale, KvCacheFormat::Bf16] {
            let geom = DsaGeometry {
                dim,
                q_heads,
                kv_heads: 1,
                head_dim: DSA_HEAD_DIM,
                idx_heads,
                idx_head_dim: DSA_IDX_HEAD_DIM,
                topk: DSA_TOPK,
                idx_norm_eps: 1e-6,
                attn_scale: 0.0625,
                idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
                kv_format: kv_fmt,
                indexer_format: IndexerCacheFormat::Fp8Group128,
                max_context: DSA_MAX_CONTEXT,
                even_batches: false,
                decode_idx_fastpath: false,
                dsa_dense_short: false,
                dsa_fp8_mme: false,
                dsa_fp8_mme_decode: false,
                dsa_contig_kv: false,
            };
            let need = DsaAttnTiledWork::bytes_needed(geom, DSA_ATTN_TILE_Q, DSA_ATTN_WAVE_Q);
            let need64 = DsaAttnTiledWork::bytes_needed(geom, DSA_ATTN_TILE_Q, 64);
            if name == "Flash" {
                assert_eq!(need, 209 << 20, "Flash 32-row/256-wave scratch must be 209 MiB");
                assert_eq!(need64, 155 << 20, "Flash 32-row/64-wave scratch must be 155 MiB");
            } else {
                assert_eq!(need, (168 << 20) + (512 << 10), "Nano 32-row/256-wave scratch must be 168.5 MiB");
                assert_eq!(need64, (141 << 20) + (512 << 10), "Nano 32-row/64-wave scratch must be 141.5 MiB");
            }

            let mut t = Take { from: hbm, used: 0 };
            let kv_el = if geom.is_fp8_kv() { 1 } else { 2 };
            let k_cache = t.take(256, DSA_MAX_CONTEXT, kv_el).unwrap();
            let v_cache = t.take(256, DSA_MAX_CONTEXT, kv_el).unwrap();
            let kv_scale = geom.is_fp8_kv().then(|| t.take(4, DSA_MAX_CONTEXT, 4).unwrap());
            let cur = t.take(1, 1, 4).unwrap();
            let q = t.take(256 * q_heads, 1024, 2).unwrap();
            let ki = t.take(256, 1024, 2).unwrap();
            let vi = t.take(256, 1024, 2).unwrap();
            let opos = t.take(2048, 1024, 4).unwrap();
            let ao = t.take(256 * q_heads, 1024, 2).unwrap();
            let scratch = t.take(1, (need / 4) as u32, 4).unwrap();
            let work =
                DsaAttnTiledWork::bind(scratch, geom, DSA_ATTN_TILE_Q, DSA_ATTN_WAVE_Q).unwrap();
            assert_eq!(work.used_bytes, need);
            let cache = DsaLayerCache {
                k_cache,
                v_cache,
                kv_scale,
                idx_k_cache: None,
                idx_k_scale: None,
                max_len: DSA_MAX_CONTEXT,
            };

            // Test odd, partial, single-tile, 2-tile, 3-tile, 256-wave, and full T=1,024 (4 waves)!
            for &rows in &[1u32, 4, 16, 27, 32, 50, 64, 80, 256, 512, 1024] {
                let r = u64::from(rows);
                let waves = lower_sparse_attention_tiled(
                    geom,
                    rows,
                    0,
                    q.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap(),
                    ki.subspan(0, 256 * r * 2).unwrap(),
                    vi.subspan(0, 256 * r * 2).unwrap(),
                    &cache,
                    cur,
                    opos.subspan(0, 2048 * r * 4).unwrap(),
                    &work,
                    ao.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap(),
                )
                .unwrap();
                assert_eq!(waves.len(), rows.div_ceil(DSA_ATTN_WAVE_Q) as usize);
                for (wi, steps) in waves.iter().enumerate() {
                    let wave_rows = (rows - wi as u32 * DSA_ATTN_WAVE_Q).min(DSA_ATTN_WAVE_Q);
                    let preds = dsa_dag_predecessors(steps, &[]).unwrap();
                    assert!(
                        preds.iter().all(|p| p.len() <= direct_order::MAX_WAITS),
                        "{name} {kv_fmt:?} T={rows} w={wi} exceeded MAX_WAITS=64"
                    );
                    // Verify tile-1 gather overlaps tile-0 MME (wave 0 waits only on kv_write=0; wave 1+ waits on nothing!).
                    if wave_rows > DSA_ATTN_TILE_Q {
                        let first_nt = if wave_rows % DSA_ATTN_TILE_Q != 0 {
                            wave_rows % DSA_ATTN_TILE_Q
                        } else {
                            DSA_ATTN_TILE_Q
                        };
                        let lead = usize::from(wi == 0);
                        let second_gather_idx = lead + 3 + 2 * first_nt as usize;
                        let want: Vec<usize> = if wi == 0 { vec![0] } else { vec![] };
                        assert_eq!(
                            preds[second_gather_idx], want,
                            "{name} T={rows} w={wi} tile-1 gather must overlap tile-0 MME!"
                        );
                    }

                    // Bind real g2cf_exec::Dag::with_tiled_reuse + tiled_window_pages (depth 128)!
                    let mut staged = std::collections::BTreeMap::new();
                    let mut next_k = 0u64;
                    let mut nodes = Vec::with_capacity(steps.len());
                    for (i, step) in steps.iter().enumerate() {
                        let op = match step {
                            DsaStep::Product(op) => op.clone(),
                            DsaStep::Kernel(p, tensors, scalars) => {
                                let (code_span, auth) =
                                    staged.entry(p.file).or_insert_with(|| {
                                        let sp = code
                                            .backing()
                                            .subspan(next_k, KERNEL_BYTES)
                                            .unwrap();
                                        next_k += KERNEL_BYTES;
                                        let auth = host_kernel(p.spec, None, None).unwrap();
                                        (sp, auth)
                                    });
                                let k = auth
                                    .launch(
                                        &owned,
                                        *code_span,
                                        tensors,
                                        scalars,
                                        p.space,
                                        Cache::Prefetch,
                                    )
                                    .unwrap();
                                Operation::Tpc(k)
                            }
                        };
                        nodes.push(Node { op, after: preds[i].clone() });
                    }
                    let mut reuse = work.reuse_spans();
                    if wi == 0 {
                        reuse.push(k_cache);
                        reuse.push(v_cache);
                        if let Some(sc) = kv_scale {
                            reuse.push(sc);
                        }
                    }
                    let ready =
                        Dag::with_tiled_reuse(nodes, &buffers, &reuse).unwrap_or_else(|e| {
                            panic!(
                                "Dag::with_tiled_reuse failed for {name} {kv_fmt:?} T={rows} w={wi}: {e:?}"
                            )
                        });
                    let pages =
                        Dag::tiled_window_pages(&ready, &reuse, 128).unwrap_or_else(|e| {
                            panic!(
                                "tiled_window_pages failed for {name} {kv_fmt:?} T={rows} w={wi}: {e:?}"
                            )
                        });
                    assert!(pages >= 1);
                }
            }
        }
    }
}

#[test]
fn fp8_kv_and_indexer_ue8m0_quantize_dequant_roundtrip_matches_kernel_and_bounds_error() {
    use crate::fp8::{bf16_to_f32, e4m3_to_f32, f32_to_bf16_rne, f32_to_e4m3, pow2_ceil, FP8_MAX};

    // 1. Exact UE8M0_240 bit-op scale agreement between TPC kernel formula (`ue8m0_240`) and
    //    CPU reference (`pow2_ceil((amax / 240.0).max(1e-30))`) across boundaries and edge values.
    let test_amaxes = [
        0.0f32,
        -0.0,
        1e-35,
        1e-30,
        1e-20,
        1e-6,
        0.015625,
        1.0,
        119.99,
        120.0,
        f32::from_bits(120.0f32.to_bits() + 1),
        240.0,
        f32::from_bits(240.0f32.to_bits() + 1),
        480.0,
        4096.0,
        1e4,
    ];
    for &a in &test_amaxes {
        let (sc, isc) = ue8m0_240(&[a]);
        assert!(sc.is_finite() && sc > 0.0 && isc.is_finite() && isc >= 0.0);
        if a.abs() > 1e-30 {
            let ref_sc = pow2_ceil((a.abs() / FP8_MAX).max(1e-30));
            assert_eq!(
                sc.to_bits(),
                ref_sc.to_bits(),
                "UE8M0_240 scale mismatch at amax={a}: kernel={sc} ref={ref_sc}"
            );
            assert_eq!((sc * isc - 1.0).abs(), 0.0, "exact pow2 reciprocal at amax={a}");
            assert!(
                a.abs() * isc <= FP8_MAX,
                "scaled magnitude {} exceeded fp8_143 max 240.0 at amax={a}",
                a.abs() * isc
            );
        } else {
            assert_eq!((sc, isc), (1.0, 0.0));
        }
    }

    // 2. Exact simulation of `dsa_kv_write_fp8` -> `dsa_gather_fp8` (BF16 in -> UE8M0 group-128
    //    FP8 E4M3-143 RNE -> BF16 dequant via power-of-two BF16 scale multiply) across normal,
    //    multi-scale, outlier, subnormal, and zero groups of a 256-dim K/V head.
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_f = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        2.0 * u - 1.0
    };
    let kernel_kv_roundtrip = |bf16_row: &[u16; 256]| -> ([u8; 256], [f32; 2], [f32; 256]) {
        let mut q_bytes = [0u8; 256];
        let mut scales = [1.0f32; 2];
        let mut out = [0.0f32; 256];
        for g in 0..2 {
            let base = g * 128;
            let mut vals = [0.0f32; 128];
            for i in 0..128 {
                vals[i] = bf16_to_f32(bf16_row[base + i]);
            }
            let (sc, isc) = ue8m0_240(&vals);
            scales[g] = sc;
            let sc_bf16 = bf16_to_f32(f32_to_bf16_rne(sc));
            for i in 0..128 {
                // Power-of-two multiply in F32 preserves all 7 BF16 mantissa bits, then BF16 -> FP8.
                let scaled_bf = bf16_to_f32(f32_to_bf16_rne(vals[i] * isc));
                let q = f32_to_e4m3(scaled_bf);
                q_bytes[base + i] = q;
                let deq = bf16_to_f32(f32_to_bf16_rne(e4m3_to_f32(q) * sc_bf16));
                out[base + i] = deq;
            }
        }
        (q_bytes, scales, out)
    };

    for &(group0_scale, group1_scale) in &[
        (0.0f32, 0.0f32),
        (1e-32, 1e-32),
        (0.5, 4.0),
        (12.0, 350.0),
        (0.01, 2500.0),
    ] {
        let mut row = [0u16; 256];
        for i in 0..128 {
            row[i] = f32_to_bf16_rne(next_f() * group0_scale);
        }
        for i in 128..256 {
            row[i] = f32_to_bf16_rne(next_f() * group1_scale);
        }
        let (q_bytes, scales, deq) = kernel_kv_roundtrip(&row);
        assert!(scales.iter().all(|s| s.is_finite() && *s > 0.0));
        assert!(q_bytes.iter().all(|&b| (b & 0x7F) != 0x7F), "no FP8 NaN codes allowed");
        assert!(deq.iter().all(|v| v.is_finite()), "no NaN/Inf on dequant");

        if group0_scale >= 0.01 && group1_scale >= 0.01 {
            let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
            for i in 0..256 {
                let x = f64::from(bf16_to_f32(row[i]));
                let y = f64::from(deq[i]);
                dot += x * y;
                na += x * x;
                nb += y * y;
            }
            let cos = dot / (na.sqrt() * nb.sqrt());
            assert!(
                cos > 0.998,
                "FP8 KV roundtrip cosine too low ({cos:.6}) for scales ({group0_scale}, {group1_scale})"
            );
            // Every normal-range element (> scale * 2^-6) has E4M3 3-bit mantissa error <= 6.25% + BF16 ulp.
            for g in 0..2 {
                let min_norm = scales[g] * (1.0 / 64.0);
                for i in g * 128..(g + 1) * 128 {
                    let x = bf16_to_f32(row[i]);
                    if x.abs() >= min_norm {
                        let rel = (deq[i] - x).abs() / x.abs();
                        assert!(
                            rel <= 0.067,
                            "rel err {rel:.4} > 6.7% for x={x} deq={} scale={}",
                            deq[i],
                            scales[g]
                        );
                    }
                }
            }
        }
    }

    // 3. Verify DsaCostEstimate reflects exact HBM-bandwidth reductions for FP8 KV + FP8 Indexer
    //    on Flash-422B (dim=5632, q_heads=32, idx_heads=8, topk=2048) at 128K, 256K, 1M.
    let flash_geom = |kv_format, indexer_format| DsaGeometry {
        dim: 5632,
        q_heads: 32,
        kv_heads: 1,
        head_dim: 256,
        idx_heads: 8,
        idx_head_dim: 128,
        topk: 2048,
        idx_norm_eps: 1e-6,
        attn_scale: 1.0 / 16.0,
        idx_weights_scale: 1.0 / (1024.0f32).sqrt(),
        kv_format,
        indexer_format,
        max_context: 1_048_576,
        even_batches: false,
        decode_idx_fastpath: false,
        dsa_dense_short: false,
        dsa_fp8_mme: false,
        dsa_fp8_mme_decode: false,
        dsa_contig_kv: false,
    };
    for &ctx in &[131_072u32, 262_144, 1_048_576] {
        let est_bb = DsaCostEstimate::estimate(
            flash_geom(KvCacheFormat::Bf16, IndexerCacheFormat::Bf16),
            ctx,
            1,
            false,
        );
        let est_def = DsaCostEstimate::estimate(
            flash_geom(KvCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128),
            ctx,
            1,
            true,
        );
        let est_ff = DsaCostEstimate::estimate(
            flash_geom(KvCacheFormat::Fp8Group128F32Scale, IndexerCacheFormat::Fp8Group128),
            ctx,
            1,
            true,
        );
        // Exact KV gather HBM read savings per layer per decode step: 2,048 * (1024 - 528) = 1,015,808 B.
        assert_eq!(est_def.total_hbm_bytes - est_ff.total_hbm_bytes, 2048 * 496);
        assert!(est_ff.total_hbm_bytes < est_def.total_hbm_bytes);
        assert!(est_def.total_hbm_bytes < est_bb.total_hbm_bytes);
    }
}

#[test]
fn nano_decode_hbm_index_fast_path_invariants_overlap_and_exact_topk() {
    use crate::engine::direct_abi::host_kernel;
    use g2cf_exec::{
        arena::Arena,
        packets::dag::{Dag, Node},
        tpc::{Cache, KERNEL_BYTES},
    };

    // 0. Env parser: default OFF, accepts 0/1/false/true, refuses invalid values pre-open.
    assert_eq!(parse_idx_fastpath_env(None).unwrap(), false);
    assert_eq!(parse_idx_fastpath_env(Some("")).unwrap(), false);
    assert_eq!(parse_idx_fastpath_env(Some("0")).unwrap(), false);
    assert_eq!(parse_idx_fastpath_env(Some("false")).unwrap(), false);
    assert_eq!(parse_idx_fastpath_env(Some("FALSE")).unwrap(), false);
    assert_eq!(parse_idx_fastpath_env(Some("1")).unwrap(), true);
    assert_eq!(parse_idx_fastpath_env(Some("true")).unwrap(), true);
    assert_eq!(parse_idx_fastpath_env(Some("TRUE")).unwrap(), true);
    assert!(parse_idx_fastpath_env(Some("yes")).is_err());
    assert!(parse_idx_fastpath_env(Some("2")).is_err());

    // 1. balanced_pack_ns: full 24-TPC waves for partial waves {16, 32}, exact disjoint partition of [0, topk).
    for topk in [128u32, 256, 512, 1024, 2048] {
        let max_ns = (topk / 64).min(CORES);
        for w in 0u32..=1024 {
            let ns = balanced_pack_ns(w, topk);
            assert!(ns >= 1 && ns <= max_ns, "w={w} topk={topk} ns={ns} max={max_ns}");
            let nvec = topk / 64;
            let mut prev_r1 = 0u32;
            for s in 0..ns {
                let r0 = ((s * nvec) / ns) << 6;
                let r1 = (((s + 1) * nvec) / ns) << 6;
                assert_eq!(r0, prev_r1, "gap/overlap w={w} topk={topk} ns={ns} s={s}");
                assert!(r1 <= topk);
                prev_r1 = r1;
            }
            assert_eq!(prev_r1, topk);
        }
    }
    assert_eq!(balanced_pack_ns(1, 2048), 24);
    assert_eq!(balanced_pack_ns(4, 2048), 6);
    assert_eq!(balanced_pack_ns(8, 2048), 3);
    assert_eq!(balanced_pack_ns(16, 2048), 3);
    assert_eq!(balanced_pack_ns(24, 2048), 1);
    assert_eq!(balanced_pack_ns(32, 2048), 3);

    // 2. default_chunks_batch (baseline unchanged) & fastpath_chunks_batch (exact 24-multiples for T={3,4,6,8,12,16}).
    for rows in 1u32..=64 {
        for nch in 1u32..=32 {
            let cb_base = default_chunks_batch(rows, nch);
            let cb_fast = fastpath_chunks_batch(rows, nch);
            assert!(cb_base >= 1 && cb_base <= 8 && cb_base <= nch);
            assert!(cb_fast >= 1 && cb_fast <= 8 && cb_fast <= nch);
        }
    }
    assert_eq!(default_chunks_batch(4, 32), 4);
    assert_eq!(default_chunks_batch(16, 32), 2);
    assert_eq!(fastpath_chunks_batch(1, 32), 8);
    assert_eq!(fastpath_chunks_batch(3, 32), 8);
    assert_eq!(fastpath_chunks_batch(4, 32), 6);
    assert_eq!(fastpath_chunks_batch(6, 32), 4);
    assert_eq!(fastpath_chunks_batch(8, 32), 3);
    assert_eq!(fastpath_chunks_batch(12, 32), 2);
    assert_eq!(fastpath_chunks_batch(16, 32), 3);

    let nano_base = DsaGeometry {
        dim: 3072,
        q_heads: 16,
        kv_heads: 1,
        head_dim: 256,
        idx_heads: 4,
        idx_head_dim: 128,
        topk: 2048,
        idx_norm_eps: 1e-6,
        attn_scale: 0.0625,
        idx_weights_scale: 1.0 / ((128 * 4) as f32).sqrt(),
        kv_format: KvCacheFormat::Bf16,
        indexer_format: IndexerCacheFormat::Fp8Group128,
        max_context: DSA_MAX_CONTEXT,
        even_batches: false,
        decode_idx_fastpath: false,
        dsa_dense_short: false,
        dsa_fp8_mme: false,
        dsa_fp8_mme_decode: false,
        dsa_contig_kv: false,
    };
    let nano = nano_base.with_decode_idx_fastpath(true);
    let flash = DsaGeometry {
        dim: 5632,
        q_heads: 32,
        idx_heads: 8,
        idx_weights_scale: 1.0 / ((128 * 8) as f32).sqrt(),
        kv_format: KvCacheFormat::Fp8Group128F32Scale,
        ..nano
    };
    let flash_bf16_idx = DsaGeometry {
        indexer_format: IndexerCacheFormat::Bf16,
        ..flash
    };

    let hbm_arena = Arena::hbm(0x1001_6000_8000_0000, 1u64 << 30).unwrap();
    let hbm = hbm_arena.backing();
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES).unwrap();
    let mut t = Take { from: hbm, used: 0 };
    let ikc_fp8 = t.take(128, DSA_MAX_CONTEXT, 1).unwrap();
    let iks = t.take(DSA_MAX_CONTEXT, 1, 4).unwrap();
    let ikc_bf16 = t.take(128, DSA_MAX_CONTEXT, 2).unwrap();
    let q_hbm = t.take(128, 8 * 16, 2).unwrap();
    let w_eff = t.take(64, 16, 4).unwrap();
    let out_pos = t.take(2048, 16, 4).unwrap();
    let cursor = t.take(1, 1, 4).unwrap();
    let cache_fp8 = DsaLayerCache {
        k_cache: ikc_fp8,
        v_cache: ikc_fp8,
        kv_scale: None,
        idx_k_cache: Some(ikc_fp8),
        idx_k_scale: Some(iks),
        max_len: DSA_MAX_CONTEXT,
    };
    let cache_bf16 = DsaLayerCache {
        k_cache: ikc_bf16,
        v_cache: ikc_bf16,
        kv_scale: None,
        idx_k_cache: Some(ikc_bf16),
        idx_k_scale: None,
        max_len: DSA_MAX_CONTEXT,
    };

    // 3. Single-stage 32K..=64K for FP8 raw_bf16 (T > 1) when fastpath=true, while baseline
    //    (fastpath=false) and BF16 (!raw_bf16) stay two-stage.
    let bufs_hbm = [hbm];
    let owned_hbm = [hbm, code.backing()];
    for &ak in &[36_864u32, 65_536] {
        for &rows in &[2u32, 3, 4, 8, 16] {
            assert!(!nano.uses_two_stage_scan(ak, rows, true));
            assert!(nano_base.uses_two_stage_scan(ak, rows, true));
            assert!(nano.uses_two_stage_scan(ak, rows, false));
            assert!(!flash.uses_two_stage_scan(ak, rows, true));
            assert!(flash_bf16_idx.uses_two_stage_scan(ak, rows, false));

            for g in [nano, flash] {
                let mut sc = Take { from: hbm, used: t.used };
                let raw = sc.take(ak, g.idx_heads * rows, 2).unwrap();
                let ukey = sc.take(ak, rows, 4).unwrap();
                let bm1 = sc.take(64, bitmap_groups(ak) * rows, 4).unwrap();
                let work = DsaIndexerWork {
                    chunks_batch: 1,
                    raw,
                    raw_alt: None,
                    ukey,
                    bm1,
                    cand_ukey: None,
                    cand_pos: None,
                    bm2: None,
                };
                let steps = lower_indexer_scan(
                    g,
                    rows,
                    ak,
                    0,
                    true,
                    q_hbm.subspan(0, u64::from(rows * g.idx_heads) * 128).unwrap(),
                    w_eff.subspan(0, u64::from(rows) * 64 * 4).unwrap(),
                    &cache_fp8,
                    cursor,
                    &work,
                    out_pos.subspan(0, u64::from(rows) * 2048 * 4).unwrap(),
                )
                .unwrap();
                for st in &steps {
                    if let DsaStep::Kernel(p, _, _) = st {
                        assert_ne!(p.file, "dsa_idx_pack1_gaudi2.o");
                        assert_ne!(p.file, "dsa_idx_pack2_gaudi2.o");
                    }
                }
                check_dag_host(&steps, hbm, &[], false, &format!("single64k_h{}_ak{ak}_T{rows}", g.idx_heads));
            }
        }
    }

    // 4. Ping-pong two-stage across Nano (FP8) + Flash (FP8 & BF16) + R2 half-octave buckets
    //    (192K, 384K, 768K) + partial-chunk borders (98_304, 131_200, 294_912) across T=1..=16.
    for &(label, g, cache, raw_bf16) in &[
        ("nano-fp8", nano, cache_fp8, true),
        ("flash-fp8", flash, cache_fp8, true),
        ("flash-bf16", flash_bf16_idx, cache_bf16, false),
    ] {
        let q_el = if g.is_fp8_indexer() { 1u64 } else { 2u64 };
        let raw_el = if raw_bf16 { 2u64 } else { 4u64 };
        for &ak in &[98_304u32, 131_072, 131_200, 196_608, 262_144, 294_912, 393_216, 524_288, 786_432, 1_048_576] {
            for &rows in &[1u32, 2, 3, 4, 8, 16] {
                let nch = DsaGeometry::stage1_chunks(ak);
                let cb = g.scan_chunks_batch(rows, nch);
                let nb = indexer_two_stage_batches(ak, cb);
                let bk = cb * DSA_STAGE1_CHUNK;
                let mut sc = Take { from: hbm, used: t.used };
                let raw = sc.take(bk, g.idx_heads * rows, raw_el).unwrap();
                let raw_alt = (nb >= 2).then(|| sc.take(bk, g.idx_heads * rows, raw_el).unwrap());
                let ukey = sc.take(bk, rows, 4).unwrap();
                let bm1 = sc.take(64, bitmap_groups(DSA_STAGE1_CHUNK) * cb * rows, 4).unwrap();
                let cuk = sc.take(2048, nch * rows, 4).unwrap();
                let cpos = sc.take(2048, nch * rows, 4).unwrap();
                let bm2 = sc.take(64, bitmap_groups(nch * 2048) * rows, 4).unwrap();
                let work = DsaIndexerWork {
                    chunks_batch: cb,
                    raw,
                    raw_alt,
                    ukey,
                    bm1,
                    cand_ukey: Some(cuk),
                    cand_pos: Some(cpos),
                    bm2: Some(bm2),
                };
                let steps = lower_indexer_scan(
                    g,
                    rows,
                    ak,
                    0,
                    raw_bf16,
                    q_hbm.subspan(0, u64::from(rows * g.idx_heads) * 128 * q_el).unwrap(),
                    w_eff.subspan(0, u64::from(rows) * 64 * 4).unwrap(),
                    &cache,
                    cursor,
                    &work,
                    out_pos.subspan(0, u64::from(rows) * 2048 * 4).unwrap(),
                )
                .unwrap();
                // Exact Stage-1 batch count invariant!
                let emitted_pack1 = steps
                    .iter()
                    .filter(|s| matches!(s, DsaStep::Kernel(p, _, _) if p.file == "dsa_idx_pack1_gaudi2.o"))
                    .count() as u32;
                assert_eq!(emitted_pack1, nb, "{label} ak={ak} T={rows} cb={cb} batch count mismatch");
                let preds = dsa_dag_predecessors(&steps, &[]).unwrap();
                if nb >= 2 {
                    let pack1_0 = steps
                        .iter()
                        .position(|s| matches!(s, DsaStep::Kernel(p, _, _) if p.file == "dsa_idx_pack1_gaudi2.o"))
                        .unwrap();
                    let mme_1 = pack1_0 + 1;
                    assert!(matches!(steps[mme_1], DsaStep::Product(_)));
                    assert!(
                        preds[mme_1].is_empty(),
                        "{label} ak={ak} T={rows} cb={cb}: batch-1 MME must overlap batch-0 TPC, got {:?}",
                        preds[mme_1]
                    );
                }
                let mut reuse = vec![raw, ukey, bm1, cuk, cpos];
                if let Some(alt) = raw_alt {
                    reuse.push(alt);
                }
                let mut staged = std::collections::BTreeMap::new();
                let mut next_k = 0u64;
                let mut nodes = Vec::with_capacity(steps.len());
                for (i, s) in steps.iter().enumerate() {
                    let op = match s {
                        DsaStep::Product(op) => op.clone(),
                        DsaStep::Kernel(p, args, sc_v) => {
                            let (csp, auth) = staged.entry(p.file).or_insert_with(|| {
                                let sp = code.backing().subspan(next_k, KERNEL_BYTES).unwrap();
                                next_k += KERNEL_BYTES;
                                (sp, host_kernel(p.spec, None, None).unwrap())
                            });
                            Operation::Tpc(
                                auth.launch(&owned_hbm, *csp, args, sc_v, p.space, Cache::Prefetch)
                                    .unwrap(),
                            )
                        }
                    };
                    nodes.push(Node { op, after: preds[i].clone() });
                }
                let ready = Dag::with_tiled_reuse(nodes, &bufs_hbm, &reuse)
                    .unwrap_or_else(|e| panic!("ping-pong two-stage {label} ak={ak} T={rows}: {e:?}"));
                assert!(Dag::tiled_window_pages(&ready, &reuse, 128).unwrap() > 0);
            }
        }
    }

    // 5. Exact bit-for-bit top-K equivalence across single-stage, two-stage, ties, NaN, -0.0, causal bounds.
    let mut seed = 0x1234_5678_9abc_def0u64;
    let mut next_f32 = || -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as i32 - (1 << 23)) as f32 * 1e-5
    };
    for &(len, p) in &[
        (4096usize, 0usize),
        (4096, 2047),
        (4096, 2048),
        (65_536, 33_000),
        (65_536, 65_535),
        (131_072, 131_065),
    ] {
        let mut scores: Vec<f32> = (0..len).map(|_| next_f32()).collect();
        scores[0] = -0.0;
        scores[len.min(17) - 1] = 0.0;
        if p >= 200 {
            scores[50] = f32::NAN;
            scores[51] = f32::NEG_INFINITY;
            scores[52] = f32::INFINITY;
        }
        if len >= 65_536 {
            for s in &mut scores[31_000..34_000] {
                *s = 9.5;
            }
        }
        let ukeys: Vec<u32> = scores
            .iter()
            .enumerate()
            .map(|(j, &s)| encode_ukey(s, j <= p))
            .collect();
        let n_valid = p + 1;
        let ref_single = topk_single_stage(&ukeys, n_valid, 2048);
        let ref_two = topk_two_stage(&ukeys, n_valid, 2048, DSA_STAGE1_CHUNK as usize);
        assert_eq!(ref_single, ref_two, "single vs two-stage mismatch len={len} p={p}");
        let mut seen_pad = false;
        let mut prev = -1i32;
        for &pos in &ref_single {
            if pos == -1 {
                seen_pad = true;
            } else {
                assert!(!seen_pad, "non-pad after -1 len={len} p={p}");
                assert!(pos > prev && (pos as usize) <= p, "order/causal break len={len} p={p}");
                prev = pos;
            }
        }
        let want_valid = (p + 1).min(2048);
        assert_eq!(ref_single.iter().filter(|&&x| x >= 0).count(), want_valid);
    }
}

#[test]
fn dsa_dense_short_and_fp8_mme_env_parsers_are_fail_closed() {
    for parse in [
        parse_dsa_dense_short_env,
        parse_dsa_fp8_mme_env,
        parse_dsa_fp8_mme_decode_env,
        parse_dsa_contig_kv_env,
    ] {
        assert_eq!(parse(None).unwrap(), false);
        assert_eq!(parse(Some("")).unwrap(), false);
        assert_eq!(parse(Some("0")).unwrap(), false);
        assert_eq!(parse(Some(" 0 ")).unwrap(), false);
        assert_eq!(parse(Some("1")).unwrap(), true);
        assert_eq!(parse(Some(" 1 ")).unwrap(), true);
        for bad in ["2", "-1", "true", "false", "yes", "on", "auto", "fp8"] {
            assert!(parse(Some(bad)).is_err(), "expected Err for {bad:?}");
        }
    }
    // Fail-closed KV format validation for GAUDIUM_NEMO_DSA_CONTIG_KV=1:
    assert!(validate_dsa_contig_kv_config(false, KvCacheFormat::Bf16).is_ok());
    assert!(validate_dsa_contig_kv_config(false, KvCacheFormat::Fp8Group128F32Scale).is_ok());
    assert!(validate_dsa_contig_kv_config(false, KvCacheFormat::Fp8Group128Ue8m0).is_ok());
    assert!(validate_dsa_contig_kv_config(true, KvCacheFormat::Bf16).is_ok());
    assert!(validate_dsa_contig_kv_config(true, KvCacheFormat::Fp8Group128F32Scale).is_ok());
    assert!(validate_dsa_contig_kv_config(true, KvCacheFormat::Fp8Group128Ue8m0).is_err());
}

#[test]
fn dsa_dense_short_attention_binds_validates_and_reduces_mme_launches() {
    use crate::engine::direct_abi::host_kernel;
    use g2cf_exec::{
        arena::Arena,
        packets::dag::{Dag, Node, Operation},
        tpc::{Cache, KERNEL_BYTES},
    };
    use g2cf_mme_desc::Input;

    let hbm_arena = Arena::hbm(0x1001_6000_8000_0000, 4u64 << 30).unwrap();
    let hbm = hbm_arena.backing();
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES).unwrap();
    let owned = [hbm, code.backing()];
    let buffers = [hbm];

    for (name, dim, q_heads, idx_heads) in [("Nano", 3072u32, 16u32, 4u32), ("Flash", 5632, 32, 8)]
    {
        for &(kv_fmt, fp8_mme_flag) in &[
            (KvCacheFormat::Bf16, false),
            (KvCacheFormat::Bf16, true), // BF16 KV must stay BF16 MME even when flag=1
            (KvCacheFormat::Fp8Group128F32Scale, false),
            (KvCacheFormat::Fp8Group128F32Scale, true),
        ] {
            let geom = DsaGeometry {
                dim,
                q_heads,
                kv_heads: 1,
                head_dim: DSA_HEAD_DIM,
                idx_heads,
                idx_head_dim: DSA_IDX_HEAD_DIM,
                topk: DSA_TOPK,
                idx_norm_eps: 1e-6,
                attn_scale: 0.0625,
                idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
                kv_format: kv_fmt,
                indexer_format: IndexerCacheFormat::Fp8Group128,
                max_context: DSA_MAX_CONTEXT,
                even_batches: false,
                decode_idx_fastpath: false,
                dsa_dense_short: true,
                dsa_fp8_mme: fp8_mme_flag,
                dsa_fp8_mme_decode: false,
                dsa_contig_kv: false,
            };

            assert!(geom.use_dense_short(512));
            assert!(geom.use_dense_short(2048));
            assert!(!geom.use_dense_short(4096));
            assert!(!geom.use_dense_short(0));
            assert!(!geom.use_dense_short(200));

            let mut t = Take { from: hbm, used: 0 };
            let kv_el = if geom.is_fp8_kv() { 1 } else { 2 };
            let k_cache = t.take(256, 8192, kv_el).unwrap();
            let v_cache = t.take(256, 8192, kv_el).unwrap();
            let kv_scale = geom.is_fp8_kv().then(|| t.take(4, 8192, 4).unwrap());
            let cur = t.take(1, 1, 4).unwrap();
            let q = t.take(256 * q_heads, 1024, 2).unwrap();
            let ki = t.take(256, 1024, 2).unwrap();
            let vi = t.take(256, 1024, 2).unwrap();
            let ao = t.take(256 * q_heads, 1024, 2).unwrap();
            let scratch = t.take(1, (220u64 << 20) as u32 / 4, 4).unwrap();
            let cache = DsaLayerCache {
                k_cache,
                v_cache,
                kv_scale,
                idx_k_cache: None,
                idx_k_scale: None,
                max_len: 8192,
            };

            for &active_keys in &[128u32, 512, 2048] {
                for &rows in &[1u32, 16, 27, 32, 64, 256, 1024] {
                    let wave_q = rows.min(DSA_ATTN_WAVE_Q);
                    let need = DsaDenseShortWork::bytes_needed(geom, active_keys, wave_q);
                    let sparse_need = DsaAttnTiledWork::bytes_needed(
                        geom.with_dsa_fp8_mme(false),
                        rows.min(DSA_ATTN_TILE_Q),
                        wave_q,
                    );
                    if rows >= 32 {
                        assert!(
                            need < sparse_need,
                            "{name} dense scratch {need} not < sparse {sparse_need} (k={active_keys} T={rows})"
                        );
                    }
                    let work = DsaDenseShortWork::bind(
                        scratch.subspan(0, need).unwrap(),
                        geom,
                        active_keys,
                        wave_q,
                    )
                    .unwrap();
                    assert_eq!(work.used_bytes, need);
                    assert_eq!(work.fp8_mme, geom.is_fp8_kv() && fp8_mme_flag && wave_q >= 16);

                    let r = u64::from(rows);
                    let waves = lower_dense_short_attention(
                        geom,
                        rows,
                        0,
                        q.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap(),
                        ki.subspan(0, 256 * r * 2).unwrap(),
                        vi.subspan(0, 256 * r * 2).unwrap(),
                        &cache,
                        cur,
                        &work,
                        ao.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(waves.len(), rows.div_ceil(wave_q) as usize);

                    let mut total_mme = 0usize;
                    for (wi, steps) in waves.iter().enumerate() {
                        let preds = dsa_dag_predecessors(steps, &[]).unwrap();
                        assert!(preds.iter().all(|p| p.len() <= direct_order::MAX_WAITS));
                        let mut staged = std::collections::BTreeMap::new();
                        let mut next_k = 0u64;
                        let mut nodes = Vec::with_capacity(steps.len());
                        for (i, step) in steps.iter().enumerate() {
                            let op = match step {
                                DsaStep::Product(op) => {
                                    total_mme += 1;
                                    if let Operation::Fp32(g) = op {
                                        if work.fp8_mme {
                                            assert!(
                                                matches!(
                                                    g.input(),
                                                    Input::Fp8_143 {
                                                        bias_a: 7,
                                                        bias_b: 7
                                                    }
                                                ),
                                                "{name} dense FP8 expected Fp8_143(7,7), got {:?}",
                                                g.input()
                                            );
                                        } else {
                                            assert_eq!(g.input(), Input::Bf16);
                                        }
                                    }
                                    op.clone()
                                }
                                DsaStep::Kernel(p, tensors, scalars) => {
                                    assert!(
                                        !p.file.starts_with("dsa_gather"),
                                        "dense short must NEVER launch dsa_gather*: {}",
                                        p.file
                                    );
                                    let (code_span, auth) =
                                        staged.entry(p.file).or_insert_with(|| {
                                            let sp = code
                                                .backing()
                                                .subspan(next_k, KERNEL_BYTES)
                                                .unwrap();
                                            next_k += KERNEL_BYTES;
                                            (sp, host_kernel(p.spec, None, None).unwrap())
                                        });
                                    Operation::Tpc(
                                        auth.launch(
                                            &owned,
                                            *code_span,
                                            tensors,
                                            scalars,
                                            p.space,
                                            Cache::Prefetch,
                                        )
                                        .unwrap(),
                                    )
                                }
                            };
                            nodes.push(Node {
                                op,
                                after: preds[i].clone(),
                            });
                        }
                        let mut reuse = work.reuse_spans();
                        if wi == 0 {
                            reuse.push(k_cache);
                            reuse.push(v_cache);
                            if let Some(sc) = kv_scale {
                                reuse.push(sc);
                            }
                        }
                        let ready = Dag::with_tiled_reuse(nodes, &buffers, &reuse)
                            .unwrap_or_else(|e| {
                                panic!(
                                    "dense Dag failed {name} {kv_fmt:?} fp8={fp8_mme_flag} k={active_keys} T={rows} w={wi}: {e:?}"
                                )
                            });
                        let pages = Dag::tiled_window_pages(&ready, &reuse, 128).unwrap();
                        assert!(pages >= 1);
                    }
                    // At T=1024 and active_keys in {512, 2048}, 4 waves x (1 QK + 1 PV) = 8 MME launches (vs 2,048 sparse!).
                    if rows == 1024 && (active_keys == 512 || active_keys == 2048) {
                        assert_eq!(
                            total_mme, 8,
                            "{name} T=1024 k={active_keys} expected 8 looped MME GEMMs, got {total_mme}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn dsa_fp8_mme_sparse_attention_binds_validates_overlaps_and_halves_gather_traffic() {
    use crate::engine::direct_abi::host_kernel;
    use g2cf_exec::{
        arena::Arena,
        packets::dag::{Dag, Node, Operation},
        tpc::{Cache, KERNEL_BYTES},
    };
    use g2cf_mme_desc::Input;

    let hbm_arena = Arena::hbm(0x1001_6000_8000_0000, 4u64 << 30).unwrap();
    let hbm = hbm_arena.backing();
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES).unwrap();
    let owned = [hbm, code.backing()];
    let buffers = [hbm];

    for (name, dim, q_heads, idx_heads) in [("Nano", 3072u32, 16u32, 4u32), ("Flash", 5632, 32, 8)]
    {
        let geom_fp8 = DsaGeometry {
            dim,
            q_heads,
            kv_heads: 1,
            head_dim: DSA_HEAD_DIM,
            idx_heads,
            idx_head_dim: DSA_IDX_HEAD_DIM,
            topk: DSA_TOPK,
            idx_norm_eps: 1e-6,
            attn_scale: 0.0625,
            idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
            kv_format: KvCacheFormat::Fp8Group128F32Scale,
            indexer_format: IndexerCacheFormat::Fp8Group128,
            max_context: DSA_MAX_CONTEXT,
            even_batches: false,
            decode_idx_fastpath: false,
            dsa_dense_short: false,
            dsa_fp8_mme: true,
            dsa_fp8_mme_decode: false,
            dsa_contig_kv: false,
        };
        let geom_bf16_kv = DsaGeometry {
            kv_format: KvCacheFormat::Bf16,
            ..geom_fp8
        };

        // Eligibility gates: T < 16 or BF16 KV stay on exact BF16 MME path.
        assert!(!geom_fp8.use_fp8_mme(1));
        assert!(!geom_fp8.use_fp8_mme(15));
        assert!(geom_fp8.use_fp8_mme(16));
        assert!(geom_fp8.use_fp8_mme(1024));
        assert!(!geom_bf16_kv.use_fp8_mme(1024));

        // Scratch budget strictly shrinks vs BF16 MME (`143 MiB` vs `209 MiB` Flash; `104 MiB` vs `168.5 MiB` Nano).
        let need_fp8 = DsaAttnTiledWork::bytes_needed(geom_fp8, DSA_ATTN_TILE_Q, DSA_ATTN_WAVE_Q);
        let need_bf16 = DsaAttnTiledWork::bytes_needed(
            geom_fp8.with_dsa_fp8_mme(false),
            DSA_ATTN_TILE_Q,
            DSA_ATTN_WAVE_Q,
        );
        if name == "Flash" {
            assert_eq!(need_fp8, 143 << 20);
            assert_eq!(need_bf16, 209 << 20);
        } else {
            assert_eq!(need_fp8, 104 << 20);
            assert_eq!(need_bf16, (168 << 20) + (512 << 10));
        }

        let mut t = Take { from: hbm, used: 0 };
        let k_cache = t.take(256, DSA_MAX_CONTEXT, 1).unwrap();
        let v_cache = t.take(256, DSA_MAX_CONTEXT, 1).unwrap();
        let kv_scale = Some(t.take(4, DSA_MAX_CONTEXT, 4).unwrap());
        let cur = t.take(1, 1, 4).unwrap();
        let q = t.take(256 * q_heads, 1024, 2).unwrap();
        let ki = t.take(256, 1024, 2).unwrap();
        let vi = t.take(256, 1024, 2).unwrap();
        let opos = t.take(2048, 1024, 4).unwrap();
        let ao = t.take(256 * q_heads, 1024, 2).unwrap();
        let scratch = t.take(1, (need_bf16 / 4) as u32, 4).unwrap();
        let cache = DsaLayerCache {
            k_cache,
            v_cache,
            kv_scale,
            idx_k_cache: None,
            idx_k_scale: None,
            max_len: DSA_MAX_CONTEXT,
        };

        for &rows in &[16u32, 27, 32, 64, 256, 512, 1024] {
            let tile_q = rows.min(DSA_ATTN_TILE_Q);
            let wave_q = rows.min(DSA_ATTN_WAVE_Q);
            let need = DsaAttnTiledWork::bytes_needed(geom_fp8, tile_q, wave_q);
            let work = DsaAttnTiledWork::bind(
                scratch.subspan(0, need).unwrap(),
                geom_fp8,
                tile_q,
                wave_q,
            )
            .unwrap();
            assert!(work.fp8_mme);
            assert_eq!(work.used_bytes, need);
            assert_eq!(work.reuse_spans().len(), 16);

            let r = u64::from(rows);
            let waves = lower_sparse_attention_tiled(
                geom_fp8,
                rows,
                0,
                q.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap(),
                ki.subspan(0, 256 * r * 2).unwrap(),
                vi.subspan(0, 256 * r * 2).unwrap(),
                &cache,
                cur,
                opos.subspan(0, 2048 * r * 4).unwrap(),
                &work,
                ao.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap(),
            )
            .unwrap();
            assert_eq!(waves.len(), rows.div_ceil(DSA_ATTN_WAVE_Q) as usize);

            for (wi, steps) in waves.iter().enumerate() {
                let wave_rows = (rows - wi as u32 * DSA_ATTN_WAVE_Q).min(DSA_ATTN_WAVE_Q);
                let preds = dsa_dag_predecessors(steps, &[]).unwrap();
                assert!(preds.iter().all(|p| p.len() <= direct_order::MAX_WAITS));

                // Verify tile-1 gather_fp8_mme overlaps tile-0 FP8 MME QK/PV!
                if wave_rows > tile_q {
                    let first_nt = if wave_rows % tile_q != 0 {
                        wave_rows % tile_q
                    } else {
                        tile_q
                    };
                    let lead = usize::from(wi == 0);
                    let second_gather_idx = lead + 4 + 2 * first_nt as usize;
                    let want: Vec<usize> = if wi == 0 { vec![0] } else { vec![] };
                    assert_eq!(
                        preds[second_gather_idx], want,
                        "{name} FP8 T={rows} w={wi} tile-1 gather_fp8_mme must overlap tile-0 MME!"
                    );
                }

                let mut staged = std::collections::BTreeMap::new();
                let mut next_k = 0u64;
                let mut nodes = Vec::with_capacity(steps.len());
                let mut seen_kernels = std::collections::BTreeSet::new();
                for (i, step) in steps.iter().enumerate() {
                    let op = match step {
                        DsaStep::Product(op) => {
                            if let Operation::Fp32(g) = op {
                                assert!(
                                    matches!(
                                        g.input(),
                                        Input::Fp8_143 {
                                            bias_a: 7,
                                            bias_b: 7
                                        }
                                    ),
                                    "{name} sparse FP8 MME expected Fp8_143(7,7), got {:?}",
                                    g.input()
                                );
                            }
                            op.clone()
                        }
                        DsaStep::Kernel(p, tensors, scalars) => {
                            seen_kernels.insert(p.file);
                            let (code_span, auth) = staged.entry(p.file).or_insert_with(|| {
                                let sp = code.backing().subspan(next_k, KERNEL_BYTES).unwrap();
                                next_k += KERNEL_BYTES;
                                (sp, host_kernel(p.spec, None, None).unwrap())
                            });
                            Operation::Tpc(
                                auth.launch(
                                    &owned,
                                    *code_span,
                                    tensors,
                                    scalars,
                                    p.space,
                                    Cache::Prefetch,
                                )
                                .unwrap(),
                            )
                        }
                    };
                    nodes.push(Node {
                        op,
                        after: preds[i].clone(),
                    });
                }
                assert!(seen_kernels.contains("dsa_gather_fp8_mme_gaudi2.o"));
                assert!(seen_kernels.contains("dsa_q_quant_fp8_gaudi2.o"));
                assert!(seen_kernels.contains("dsa_softmax_fp8_gaudi2.o"));
                assert!(seen_kernels.contains("dsa_out_gaudi2.o"));
                assert!(!seen_kernels.contains("dsa_gather_fp8_gaudi2.o"));
                assert!(!seen_kernels.contains("dsa_softmax_gaudi2.o"));

                let mut reuse = work.reuse_spans();
                if wi == 0 {
                    reuse.push(k_cache);
                    reuse.push(v_cache);
                    if let Some(sc) = kv_scale {
                        reuse.push(sc);
                    }
                }
                let ready = Dag::with_tiled_reuse(nodes, &buffers, &reuse).unwrap_or_else(|e| {
                    panic!("FP8 sparse Dag failed {name} T={rows} w={wi}: {e:?}")
                });
                let pages = Dag::tiled_window_pages(&ready, &reuse, 128).unwrap();
                assert!(pages >= 1);
            }
        }
    }
}

#[test]
fn dsa_fp8_mme_decode_attention_binds_validates_shrinks_scratch_and_preserves_bf16_default() {
    use crate::engine::direct_abi::host_kernel;
    use g2cf_exec::{
        arena::Arena,
        packets::dag::{Dag, Node, Operation},
        tpc::{Cache, KERNEL_BYTES},
    };
    use g2cf_mme_desc::Input;

    let hbm_arena = Arena::hbm(0x1001_6000_8000_0000, 4u64 << 30).unwrap();
    let hbm = hbm_arena.backing();
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES).unwrap();
    let owned = [hbm, code.backing()];
    let buffers = [hbm];

    for (name, dim, q_heads, idx_heads) in [("Nano", 3072u32, 16u32, 4u32), ("Flash", 5632, 32, 8)]
    {
        let geom_fp8 = DsaGeometry {
            dim,
            q_heads,
            kv_heads: 1,
            head_dim: DSA_HEAD_DIM,
            idx_heads,
            idx_head_dim: DSA_IDX_HEAD_DIM,
            topk: DSA_TOPK,
            idx_norm_eps: 1e-6,
            attn_scale: 0.0625,
            idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
            kv_format: KvCacheFormat::Fp8Group128F32Scale,
            indexer_format: IndexerCacheFormat::Fp8Group128,
            max_context: DSA_MAX_CONTEXT,
            even_batches: false,
            decode_idx_fastpath: false,
            dsa_dense_short: false,
            dsa_fp8_mme: false,
            dsa_fp8_mme_decode: true,
            dsa_contig_kv: false,
        };
        let geom_default = geom_fp8.with_dsa_fp8_mme_decode(false);
        let geom_bf16_kv = DsaGeometry {
            kv_format: KvCacheFormat::Bf16,
            ..geom_fp8
        };

        // Eligibility gates: strictly 1..=16 + FP8 KV + explicit opt-in flag.
        assert!(!geom_fp8.use_fp8_mme_decode(0));
        assert!(geom_fp8.use_fp8_mme_decode(1));
        assert!(geom_fp8.use_fp8_mme_decode(4));
        assert!(geom_fp8.use_fp8_mme_decode(8));
        assert!(geom_fp8.use_fp8_mme_decode(DSA_FP8_MME_DECODE_MAX_ROWS));
        assert!(!geom_fp8.use_fp8_mme_decode(DSA_FP8_MME_DECODE_MAX_ROWS + 1));
        assert!(!geom_default.use_fp8_mme_decode(1));
        assert!(!geom_default.use_fp8_mme_decode(4));
        assert!(!geom_bf16_kv.use_fp8_mme_decode(1));
        assert!(!geom_bf16_kv.use_fp8_mme_decode(4));

        // Prefill T >= 16 must NOT activate when only `dsa_fp8_mme_decode` is set (`dsa_fp8_mme=false`).
        assert!(!geom_fp8.use_fp8_mme(16));
        assert!(!geom_fp8.use_fp8_mme(256));

        let mut t = Take { from: hbm, used: 0 };
        let k_cache = t.take(256, DSA_MAX_CONTEXT, 1).unwrap();
        let v_cache = t.take(256, DSA_MAX_CONTEXT, 1).unwrap();
        let kv_scale = Some(t.take(4, DSA_MAX_CONTEXT, 4).unwrap());
        let cur = t.take(1, 1, 4).unwrap();
        let q = t.take(256 * q_heads, 16, 2).unwrap();
        let ki = t.take(256, 16, 2).unwrap();
        let vi = t.take(256, 16, 2).unwrap();
        let opos = t.take(2048, 16, 4).unwrap();
        let ao = t.take(256 * q_heads, 16, 2).unwrap();
        let scratch = t.take(1, (128u64 << 20) as u32 / 4, 4).unwrap();
        let cache = DsaLayerCache {
            k_cache,
            v_cache,
            kv_scale,
            idx_k_cache: None,
            idx_k_scale: None,
            max_len: DSA_MAX_CONTEXT,
        };

        for &rows in &[1u32, 2, 4, 8, 16] {
            let need_fp8 = DsaAttnDecodeWork::bytes_needed(geom_fp8, rows);
            let need_bf16 = DsaAttnDecodeWork::bytes_needed(geom_default, rows);
            assert!(
                need_fp8 < need_bf16,
                "{name} T={rows}: FP8 decode scratch {need_fp8} must be < BF16 {need_bf16}"
            );
            if rows == 1 {
                if name == "Flash" {
                    assert_eq!(need_fp8, 1_458_176); // 1.391 MiB vs 2.422 MiB (-42.6%)
                    assert_eq!(need_bf16, 2_539_520);
                } else {
                    assert_eq!(need_fp8, 1_261_568); // 1.203 MiB vs 2.211 MiB (-45.6%)
                    assert_eq!(need_bf16, 2_318_336);
                }
            }

            let r = u64::from(rows);
            let q_sub = q.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap();
            let k_sub = ki.subspan(0, 256 * r * 2).unwrap();
            let v_sub = vi.subspan(0, 256 * r * 2).unwrap();
            let op_sub = opos.subspan(0, 2048 * r * 4).unwrap();
            let ao_sub = ao.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap();

            // 1. Default (`dsa_fp8_mme_decode=false`) matches `lower_sparse_attention` identically.
            let w_def =
                DsaAttnDecodeWork::bind(scratch.subspan(0, need_bf16).unwrap(), geom_default, rows)
                    .unwrap();
            assert!(!w_def.fp8_mme);
            assert_eq!(w_def.used_bytes, need_bf16);
            let steps_def = lower_sparse_attention_decode(
                geom_default, rows, 0, q_sub, k_sub, v_sub, &cache, cur, op_sub, &w_def, ao_sub,
            )
            .unwrap();
            let steps_ref = lower_sparse_attention(
                geom_default,
                rows,
                0,
                q_sub,
                k_sub,
                v_sub,
                &cache,
                cur,
                op_sub,
                w_def.kg,
                w_def.vg,
                w_def.scores,
                w_def.p,
                w_def.stats,
                w_def.ao_part,
                ao_sub,
            )
            .unwrap();
            assert_eq!(steps_def.len(), steps_ref.len());
            for (a, b) in steps_def.iter().zip(&steps_ref) {
                match (a, b) {
                    (DsaStep::Kernel(pa, ta, sa), DsaStep::Kernel(pb, tb, sb)) => {
                        assert_eq!(pa.file, pb.file);
                        assert_eq!(sa, sb);
                        assert_eq!(ta.len(), tb.len());
                    }
                    (DsaStep::Product(Operation::Fp32(ga)), DsaStep::Product(Operation::Fp32(gb))) => {
                        assert_eq!(ga.input(), Input::Bf16);
                        assert_eq!(ga.input(), gb.input());
                        assert_eq!(ga.matrix_spans(), gb.matrix_spans());
                    }
                    _ => panic!("{name} T={rows} default decode step diverged from baseline"),
                }
            }

            // 2. Enabled (`dsa_fp8_mme_decode=true`) emits FP8 MME kernels + Fp8_143(7,7) GEMMs,
            //    shrinks scratch, allows `q_quant_fp8` || `gather_fp8_mme` overlap, and passes DAG checks.
            let w_fp8 =
                DsaAttnDecodeWork::bind(scratch.subspan(0, need_fp8).unwrap(), geom_fp8, rows)
                    .unwrap();
            assert!(w_fp8.fp8_mme);
            assert_eq!(w_fp8.used_bytes, need_fp8);
            let steps_fp8 = lower_sparse_attention_decode(
                geom_fp8, rows, 0, q_sub, k_sub, v_sub, &cache, cur, op_sub, &w_fp8, ao_sub,
            )
            .unwrap();
            assert_eq!(steps_fp8.len(), 5 + 2 * rows as usize);
            let preds = dsa_dag_predecessors(&steps_fp8, &[]).unwrap();
            // Step 2 (`dsa_q_quant_fp8`) only reads `q` and writes disjoint `(q_fp8, q_scale)`, so
            // under dataflow scheduling it has zero wait on `kv_write` (0) or `gather_fp8_mme` (1).
            assert!(
                preds[2].is_empty(),
                "{name} T={rows}: dsa_q_quant_fp8 should overlap kv_write/gather, got {:?}",
                preds[2]
            );
            assert!(preds.iter().all(|p| p.len() <= direct_order::MAX_WAITS));

            let mut staged = std::collections::BTreeMap::new();
            let mut next_k = 0u64;
            let mut nodes = Vec::with_capacity(steps_fp8.len());
            let mut seen_kernels = std::collections::BTreeSet::new();
            let mut fp8_gemms = 0usize;
            for (i, step) in steps_fp8.iter().enumerate() {
                let op = match step {
                    DsaStep::Product(op) => {
                        if let Operation::Fp32(g) = op {
                            assert!(
                                matches!(g.input(), Input::Fp8_143 { bias_a: 7, bias_b: 7 }),
                                "{name} decode FP8 MME expected Fp8_143(7,7), got {:?}",
                                g.input()
                            );
                            fp8_gemms += 1;
                        }
                        op.clone()
                    }
                    DsaStep::Kernel(p, tensors, scalars) => {
                        seen_kernels.insert(p.file);
                        let (code_span, auth) = staged.entry(p.file).or_insert_with(|| {
                            let sp = code.backing().subspan(next_k, KERNEL_BYTES).unwrap();
                            next_k += KERNEL_BYTES;
                            (sp, host_kernel(p.spec, None, None).unwrap())
                        });
                        Operation::Tpc(
                            auth.launch(&owned, *code_span, tensors, scalars, p.space, Cache::Prefetch)
                                .unwrap(),
                        )
                    }
                };
                nodes.push(Node { op, after: preds[i].clone() });
            }
            assert_eq!(fp8_gemms, 2 * rows as usize);
            assert!(seen_kernels.contains("dsa_kv_write_fp8_gaudi2.o"));
            assert!(seen_kernels.contains("dsa_gather_fp8_mme_gaudi2.o"));
            assert!(seen_kernels.contains("dsa_q_quant_fp8_gaudi2.o"));
            assert!(seen_kernels.contains("dsa_softmax_fp8_gaudi2.o"));
            assert!(seen_kernels.contains("dsa_out_gaudi2.o"));
            assert!(!seen_kernels.contains("dsa_gather_fp8_gaudi2.o"));
            assert!(!seen_kernels.contains("dsa_softmax_gaudi2.o"));

            let reuse = [k_cache, v_cache, kv_scale.unwrap()];
            let ready = Dag::with_tiled_reuse(nodes, &buffers, &reuse)
                .unwrap_or_else(|e| panic!("FP8 decode Dag failed {name} T={rows}: {e:?}"));
            let pages = Dag::tiled_window_pages(&ready, &reuse, 128).unwrap();
            assert!(pages >= 1);
        }

        // Fail-closed on undersized scratch or rows mismatch.
        let need1 = DsaAttnDecodeWork::bytes_needed(geom_fp8, 1);
        assert!(DsaAttnDecodeWork::bind(scratch.subspan(0, need1 - 128).unwrap(), geom_fp8, 1).is_err());
        assert!(DsaAttnDecodeWork::bind(scratch.subspan(0, need1).unwrap(), geom_fp8, 0).is_err());

        // Uncached tiled fallback (`DsaAttnTiledWork`) respects `dsa_fp8_mme_decode` ONLY for
        // `wave_rows < 16` (`dsa_fp8_mme=false` keeps `wave_rows >= 16` strictly BF16!).
        let tw_t4 = DsaAttnTiledWork::bind(
            scratch.subspan(0, DsaAttnTiledWork::bytes_needed(geom_fp8, 4, 4)).unwrap(),
            geom_fp8,
            4,
            4,
        )
        .unwrap();
        assert!(tw_t4.fp8_mme);
        let tw_t16 = DsaAttnTiledWork::bind(
            scratch
                .subspan(0, DsaAttnTiledWork::bytes_needed(geom_fp8, 16, 16))
                .unwrap(),
            geom_fp8,
            16,
            16,
        )
        .unwrap();
        assert!(!tw_t16.fp8_mme);
    }
}

#[test]
fn dsa_contig_kv_exact_mask_binds_validates_reduces_launches_and_fits_scratch() {
    use crate::engine::direct_abi::host_kernel;
    use g2cf_exec::{
        arena::Arena,
        packets::dag::{Dag, Node, Operation},
        tpc::{Cache, KERNEL_BYTES},
    };
    use g2cf_mme_desc::Input;

    // Verify head slicing bounds for balanced_masked_softmax_hs across BF16 (128-aligned) & FP8 (256-aligned).
    for &q_heads in &[16u32, 32] {
        for &k_len in &[2176u32, 2304, 4096, 8192] {
            for &rows in &[1u32, 4, 8, 16, 24, 64, 256] {
                for &fp8 in &[false, true] {
                    let hs = balanced_masked_softmax_hs(rows, q_heads, k_len, fp8);
                    assert!((1..=q_heads).contains(&hs));
                    let h_per_s = q_heads.div_ceil(hs);
                    assert!(hs * h_per_s >= q_heads);
                    assert!((hs - 1) * h_per_s < q_heads);
                }
            }
        }
    }

    let hbm_arena = Arena::hbm(0x1001_6000_8000_0000, 4u64 << 30).unwrap();
    let hbm = hbm_arena.backing();
    let code = Arena::hbm(0x1001_60f8_0000_0000, 32 * KERNEL_BYTES).unwrap();
    let owned = [hbm, code.backing()];
    let buffers = [hbm];

    for (name, dim, q_heads, idx_heads) in [("Nano", 3072u32, 16u32, 4u32), ("Flash", 5632, 32, 8)]
    {
        for &(kv_fmt, fp8_mme_flag, fp8_dec_flag) in &[
            (KvCacheFormat::Bf16, false, false),
            (KvCacheFormat::Bf16, true, true), // BF16 KV must stay strictly BF16 MME
            (KvCacheFormat::Fp8Group128F32Scale, false, false),
            (KvCacheFormat::Fp8Group128F32Scale, true, true),
        ] {
            let geom = DsaGeometry {
                dim,
                q_heads,
                kv_heads: 1,
                head_dim: DSA_HEAD_DIM,
                idx_heads,
                idx_head_dim: DSA_IDX_HEAD_DIM,
                topk: DSA_TOPK,
                idx_norm_eps: 1e-6,
                attn_scale: 0.0625,
                idx_weights_scale: 1.0 / ((128 * idx_heads) as f32).sqrt(),
                kv_format: kv_fmt,
                indexer_format: IndexerCacheFormat::Fp8Group128,
                max_context: DSA_MAX_CONTEXT,
                even_batches: false,
                decode_idx_fastpath: false,
                dsa_dense_short: true,
                dsa_fp8_mme: fp8_mme_flag,
                dsa_fp8_mme_decode: fp8_dec_flag,
                dsa_contig_kv: true,
            };

            // Eligibility gate: strictly 2,048 < active_keys <= 8,192 (256-aligned for FP8 MME so
            // partialStore == 0, 128-aligned for BF16 MME), prefill rows >= 16.
            assert!(!geom.use_contig_kv(0, 64));
            assert!(!geom.use_contig_kv(2048, 64));
            assert_eq!(geom.use_contig_kv(2176, 64), !geom.use_fp8_mme(64));
            assert!(geom.use_contig_kv(2304, 64));
            assert!(!geom.use_contig_kv(4096, 1));
            assert!(!geom.use_contig_kv(4096, 8));
            assert!(geom.use_contig_kv(4096, DSA_CONTIG_KV_MIN_ROWS));
            assert!(geom.use_contig_kv(8192, 1024));
            assert!(!geom.use_contig_kv(8320, 64));
            assert!(!geom.use_contig_kv(4096, 0));
            assert!(!geom.with_dsa_contig_kv(false).use_contig_kv(4096, 64));

            let mut t = Take { from: hbm, used: 0 };
            let kv_el = if geom.is_fp8_kv() { 1 } else { 2 };
            let k_cache = t.take(256, 16_384, kv_el).unwrap();
            let v_cache = t.take(256, 16_384, kv_el).unwrap();
            let kv_scale = geom.is_fp8_kv().then(|| t.take(4, 16_384, 4).unwrap());
            let cur = t.take(1, 1, 4).unwrap();
            let q = t.take(256 * q_heads, 1024, 2).unwrap();
            let ki = t.take(256, 1024, 2).unwrap();
            let vi = t.take(256, 1024, 2).unwrap();
            let opos = t.take(DSA_TOPK, 1024, 4).unwrap();
            let ao = t.take(256 * q_heads, 1024, 2).unwrap();
            let scratch = t.take(1, (220u64 << 20) as u32 / 4, 4).unwrap();
            let cache = DsaLayerCache {
                k_cache,
                v_cache,
                kv_scale,
                idx_k_cache: None,
                idx_k_scale: None,
                max_len: 16_384,
            };

            let key_buckets: &[u32] = if geom.is_fp8_kv() && fp8_mme_flag {
                // Fail-closed: non-256-aligned bucket rejected in FP8 MME mode (`partialStore == 0`).
                assert!(DsaContigKvWork::bind(scratch, geom, 2176, 64).is_err());
                &[2304u32, 4096, 8192]
            } else {
                &[2176u32, 2304, 4096, 8192]
            };
            for &active_keys in key_buckets {
                for &rows in &[1u32, 4, 16, 42, 48, 64, 100, 256, 1024] {
                    let wave_q = rows.min(DSA_ATTN_WAVE_Q);
                    let need = DsaContigKvWork::bytes_needed(geom, active_keys, wave_q);
                    if rows >= 64 {
                        let sparse_need = DsaAttnTiledWork::bytes_needed(
                            geom,
                            rows.min(DSA_ATTN_TILE_Q),
                            wave_q,
                        );
                        assert!(
                            need < sparse_need,
                            "{name} contig scratch {need} not < sparse {sparse_need} (k={active_keys} T={rows} fmt={kv_fmt:?} fp8={fp8_mme_flag})"
                        );
                    }
                    let work = DsaContigKvWork::bind(
                        scratch.subspan(0, need).unwrap(),
                        geom,
                        active_keys,
                        wave_q,
                    )
                    .unwrap();
                    assert_eq!(work.used_bytes, need);
                    let expect_fp8 = geom.is_fp8_kv()
                        && ((wave_q >= DSA_FP8_MME_MIN_ROWS && fp8_mme_flag)
                            || (wave_q < DSA_FP8_MME_MIN_ROWS && fp8_dec_flag));
                    assert_eq!(work.fp8_mme, expect_fp8);

                    let r = u64::from(rows);
                    let waves = lower_contig_kv_attention(
                        geom,
                        rows,
                        0,
                        q.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap(),
                        ki.subspan(0, 256 * r * 2).unwrap(),
                        vi.subspan(0, 256 * r * 2).unwrap(),
                        &cache,
                        cur,
                        opos.subspan(0, u64::from(DSA_TOPK) * r * 4).unwrap(),
                        &work,
                        ao.subspan(0, u64::from(256 * q_heads) * r * 2).unwrap(),
                    )
                    .unwrap();
                    assert_eq!(waves.len(), rows.div_ceil(wave_q) as usize);

                    let mut total_mme = 0usize;
                    let mut seen_masked = false;
                    for (wi, steps) in waves.iter().enumerate() {
                        let preds = dsa_dag_predecessors(steps, &[]).unwrap();
                        assert!(preds.iter().all(|p| p.len() <= direct_order::MAX_WAITS));
                        let mut staged = std::collections::BTreeMap::new();
                        let mut next_k = 0u64;
                        let mut nodes = Vec::with_capacity(steps.len());
                        for (i, step) in steps.iter().enumerate() {
                            let op = match step {
                                DsaStep::Product(op) => {
                                    total_mme += 1;
                                    if let Operation::Fp32(g) = op {
                                        if work.fp8_mme {
                                            assert!(
                                                matches!(
                                                    g.input(),
                                                    Input::Fp8_143 { bias_a: 7, bias_b: 7 }
                                                ),
                                                "{name} contig FP8 expected Fp8_143(7,7), got {:?}",
                                                g.input()
                                            );
                                        } else {
                                            assert_eq!(g.input(), Input::Bf16);
                                        }
                                    }
                                    op.clone()
                                }
                                DsaStep::Kernel(p, tensors, scalars) => {
                                    assert!(
                                        !p.file.starts_with("dsa_gather"),
                                        "contig-KV must NEVER launch dsa_gather*: {}",
                                        p.file
                                    );
                                    if p.file.starts_with("dsa_softmax_masked_") {
                                        seen_masked = true;
                                    }
                                    let (code_span, auth) =
                                        staged.entry(p.file).or_insert_with(|| {
                                            let sp = code
                                                .backing()
                                                .subspan(next_k, KERNEL_BYTES)
                                                .unwrap();
                                            next_k += KERNEL_BYTES;
                                            (sp, host_kernel(p.spec, None, None).unwrap())
                                        });
                                    Operation::Tpc(
                                        auth.launch(
                                            &owned,
                                            *code_span,
                                            tensors,
                                            scalars,
                                            p.space,
                                            Cache::Prefetch,
                                        )
                                        .unwrap(),
                                    )
                                }
                            };
                            nodes.push(Node {
                                op,
                                after: preds[i].clone(),
                            });
                        }
                        let mut reuse = work.reuse_spans();
                        if wi == 0 {
                            reuse.push(k_cache);
                            reuse.push(v_cache);
                            if let Some(sc) = kv_scale {
                                reuse.push(sc);
                            }
                        }
                        let ready = Dag::with_tiled_reuse(nodes, &buffers, &reuse)
                            .unwrap_or_else(|e| {
                                panic!(
                                    "contig Dag failed {name} {kv_fmt:?} fp8={fp8_mme_flag} k={active_keys} T={rows} w={wi}: {e:?}"
                                )
                            });
                        let pages = Dag::tiled_window_pages(&ready, &reuse, 128).unwrap();
                        assert!(pages >= 1 && pages <= 512, "unexpected pages={pages}");
                    }
                    assert!(seen_masked);
                    if rows == 1024 {
                        // <= 64 batched MME launches (32 for Nano & Flash <=4K, 64 for Flash 8K)
                        // vs 2,048 per-token sparse launches (32x–64x reduction).
                        assert!(
                            total_mme <= 64,
                            "{name} T=1024 k={active_keys} expected <= 64 MME GEMMs, got {total_mme}"
                        );
                    }
                }
            }

            // Fail-closed bounds on DsaContigKvWork::bind.
            let need = DsaContigKvWork::bytes_needed(geom, 8192, 64);
            assert!(DsaContigKvWork::bind(scratch.subspan(0, need - 128).unwrap(), geom, 8192, 64).is_err());
            assert!(DsaContigKvWork::bind(scratch, geom, 8320, 64).is_err());
            assert!(DsaContigKvWork::bind(scratch, geom, 4096, 0).is_err());
        }
    }
}

#[test]
fn dsa_dag_predecessors_enforces_wait_limit_controls_rejections_and_interlocking_joins() {
    use crate::engine::direct_order::{self, Access};
    use g2cf_exec::arena::Arena;
    use g2cf_exec::packets::dag::Operation;
    use g2cf_mme_desc::{Bf16Matrix, Gemm};

    let arena = Arena::hbm(0x1001_6000_8000_0000, 64 * 1024 * 1024).unwrap();
    let tile_bytes = 64u64 * 2;   // [1, 64] BF16 = 128 B
    let b_bytes = 64u64 * 64 * 2; // [64, 64] BF16 = 8,192 B
    let in_a = arena.backing().subspan(0, tile_bytes).unwrap();
    let in_b = arena.backing().subspan(tile_bytes, b_bytes).unwrap();
    let out_pool_off = 128 * tile_bytes;

    let make_gemm = |m: u32, a_sp: Span, c_sp: Span| -> DsaStep {
        let a = Bf16Matrix::new(a_sp.address(), a_sp.bytes(), 64);
        let b = Bf16Matrix::new(in_b.address(), in_b.bytes(), 64);
        let c = Bf16Matrix::new(c_sp.address(), c_sp.bytes(), 64);
        DsaStep::Product(Operation::Gemm(Gemm::bf16(m, 64, 64, a, b, c).unwrap()))
    };
    let make_writer = |idx: usize| -> DsaStep {
        let dst = arena.backing().subspan(out_pool_off + idx as u64 * tile_bytes, tile_bytes).unwrap();
        make_gemm(1, in_a, dst)
    };

    // 1) Exact MAX_WAITS (64) stays unchanged; over-limit (65, 130) repairs to <= MAX_WAITS.
    for writers in [direct_order::MAX_WAITS, direct_order::MAX_WAITS + 1, 130] {
        let mut steps: Vec<DsaStep> = (0..writers).map(&make_writer).collect();
        let a_all = arena.backing().subspan(out_pool_off, writers as u64 * tile_bytes).unwrap();
        let c_all = arena.backing().subspan(out_pool_off + 256 * tile_bytes, writers as u64 * tile_bytes).unwrap();
        steps.push(make_gemm(writers as u32, a_all, c_all));

        let accesses: Vec<Access> = steps.iter().map(dsa_step_access).collect();
        let got = dsa_dag_predecessors(&steps, &[]).unwrap();
        assert_eq!(got, direct_order::bounded_predecessors(&accesses, &[]).unwrap());
        assert!(got.iter().all(|p| p.len() <= direct_order::MAX_WAITS));
        if writers == direct_order::MAX_WAITS {
            assert_eq!(got, direct_order::predecessors(&accesses, &[]).unwrap());
            assert_eq!(got[writers].len(), direct_order::MAX_WAITS);
        } else {
            assert_eq!(got[writers].len(), direct_order::MAX_WAITS);
        }
    }

    // 2) Valid control edges are preserved; invalid control edges match direct_order errors.
    let ctrl_steps: Vec<DsaStep> = (0..4).map(&make_writer).collect();
    let ctrl_preds = dsa_dag_predecessors(&ctrl_steps, &[(0, 2), (2, 3)]).unwrap();
    assert_eq!(ctrl_preds, vec![vec![], vec![], vec![0], vec![2]]);
    let accesses: Vec<Access> = ctrl_steps.iter().map(dsa_step_access).collect();
    for bad in [&[(2, 1)][..], &[(0, 4)][..], &[(1, 1)][..]] {
        let err = dsa_dag_predecessors(&ctrl_steps, bad).unwrap_err().to_string();
        assert_eq!(err, direct_order::bounded_predecessors(&accesses, bad).unwrap_err());
    }

    // 3) Adversarial 2-stage interlocking cascade built from real DsaSteps:
    //    steps[0..64]   -> out_pool[0..64]
    //    steps[64..128] -> out_pool[64..128]
    //    steps[128]     -> reads out_pool[0..64] (64 waits), writes c_out right after out_pool[127]
    //    steps[129]     -> reads out_pool[64..128] + c_out[0] (65 waits -> repair pushes 128 to 65!)
    let mut cascade: Vec<DsaStep> = (0..128).map(&make_writer).collect();
    let buf_a = arena.backing().subspan(out_pool_off, 64 * tile_bytes).unwrap();
    let c_out = arena.backing().subspan(out_pool_off + 128 * tile_bytes, 64 * tile_bytes).unwrap();
    cascade.push(make_gemm(64, buf_a, c_out));
    let buf_b_and_c = arena.backing().subspan(out_pool_off + 64 * tile_bytes, 65 * tile_bytes).unwrap();
    let fin65 = arena.backing().subspan(out_pool_off + 256 * tile_bytes, 65 * tile_bytes).unwrap();
    cascade.push(make_gemm(65, buf_b_and_c, fin65));

    let cas_accesses: Vec<Access> = cascade.iter().map(dsa_step_access).collect();
    let raw = direct_order::predecessors(&cas_accesses, &[]).unwrap();
    assert_eq!((raw[128].len(), raw[129].len()), (64, 65));
    let got = dsa_dag_predecessors(&cascade, &[]).unwrap();
    assert_eq!(got, direct_order::bounded_predecessors(&cas_accesses, &[]).unwrap());
    assert!(got.iter().all(|p| p.len() <= direct_order::MAX_WAITS));
    let mut reach = vec![vec![false; cascade.len()]; cascade.len()];
    for (j, list) in got.iter().enumerate() {
        for &p in list {
            reach[j][p] = true;
            for i in 0..p {
                if reach[p][i] {
                    reach[j][i] = true;
                }
            }
        }
    }
    for i in 0..64 {
        assert!(reach[128][i], "DSA cascade lost dependency {i} -> 128");
    }
    for i in 64..=128 {
        assert!(reach[129][i], "DSA cascade lost dependency {i} -> 129");
    }
}

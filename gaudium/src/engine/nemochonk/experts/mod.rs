//! NemoChonk (Mistral 5) MXFP4 routed experts, routing, dense FFN (BF16 & FP8), single-stream
//! MTP MoE, S-stream wide residuals, final readout/norm, and FP32 LM head on the Direct-SCAL engine.

pub(crate) mod activation;
pub mod blocks_check;
pub mod card_check;
pub mod dense;
pub(crate) mod direct_kernels;
pub mod moe;
pub mod storage;
pub mod weights;
pub mod wide;

#[cfg(test)]
mod tests {
    use super::dense::{
        emit_dense_ffn, emit_embed_and_wres_init, emit_final_head_chunks, DenseFfnConfig,
        DenseFfnScratchLayout, NemoChonkDenseFfnBlock,
    };
    use super::direct_kernels::{HostLauncher, DEFS};
    use super::moe::{
        emit_mtp_moe, emit_shortcut_moe, MoeBlockConfig, MoeScratchLayout, MtpMoeConfig,
        MtpMoeScratchLayout, NemoChonkExpertsBlock,
    };
    use super::weights::{DensePrecision, HeadWeightsPlan};
    use crate::engine::direct_abi::{host_table, TableTexts};
    use crate::engine::nemochonk::block::{BlockKindImpl, BlockPlanRequest, SublayerKind};
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
    use crate::engine::nemochonk::spec::FfnSpec;
    use g2cf_exec::{
        arena::{Arena, Span},
        packets::{
            dag::{Dag, Node},
            SyncPool,
        },
        tpc::KERNEL_BYTES,
    };

    /// Full offline DAG dataflow & completion-window verification for BOTH Nano and Flash across
    /// `T = 1, 4, 8, 64, 256, 512`:
    /// - verifies every TPC kernel contract and SHA-384 pin (when `GAUDIUM_KERNELS` is set)
    /// - proves zero read-before-write / write-write hazards via `Dag::new_tiled_mixed_pipeline`
    /// - proves every DAG stays strictly below the 128-slot SCAL completion window
    /// - verifies BF16 & FP8 Dense FFN, BF16 & FP8-shared MoE, Flash 2.625 GiB split MXFP4 pools,
    ///   single-stream MTP MoE (Nano `shortcut_moe=true` & Flash `shortcut_moe=false`), Embed, Head
    #[test]
    fn nano_and_flash_expert_dense_and_head_programs_pass_dag_dataflow_checks() {
        let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
        let read = dir.as_ref().map(|d| TableTexts::load(&DEFS, d).expect("load real kernels"));
        let auth = host_table(&DEFS, read.as_ref()).expect("host_table");

        let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
            .unwrap()
            .backing();
        let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
        let staged: Vec<_> = auth
            .iter()
            .enumerate()
            .map(|(i, k)| (code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
            .collect();

        let check_dag = |nodes: &[Node], buffers: &[Span], what: &str| {
            let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
            let dag = Dag::new_tiled_mixed_pipeline(nodes, buffers, commands, &staged, &pool)
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert!(
                dag.increments() < 128,
                "{what}: {} completions >= 128",
                dag.increments()
            );
        };

        for (label, spec) in [
            ("Nano", nano_spec_for_tests()),
            ("Flash", flash_spec_for_tests()),
        ] {
            let moe_block = spec
                .blocks
                .iter()
                .find(|b| matches!(b.ffn, Some(FfnSpec::ShortcutMoe(_))))
                .expect("MoE block");
            let dense_block = spec
                .blocks
                .iter()
                .find(|b| matches!(b.ffn, Some(FfnSpec::Dense(_))))
                .expect("Dense block");

            // 1) BlockKindImpl memory accounting for BF16 & FP8 MoE and Dense FFN.
            for prec in [DensePrecision::Bf16, DensePrecision::Fp8] {
                let moe_impl =
                    NemoChonkExpertsBlock::new_with_precision(&spec, moe_block, prec).unwrap();
                let dense_impl =
                    NemoChonkDenseFfnBlock::new_with_precision(&spec, dense_block, prec).unwrap();
                let req_moe = BlockPlanRequest {
                    block_index: moe_block.block_idx,
                    kind: SublayerKind::Experts,
                    max_ctx: 131_072,
                    lanes: 4,
                    max_step_rows: 16,
                    tile_rows: 512,
                    prefix_slots: 0,
                    rollback_slots_per_lane: 0,
                };
                let moe_bytes = moe_impl.plan_bytes(&req_moe).expect("moe plan_bytes");
                assert_eq!(moe_impl.state_layout(&req_moe).unwrap().len(), 0);
                assert!(moe_bytes.weights > 1 << 30);
                assert_eq!(moe_bytes.kv_cache_per_lane, 0);

                let req_dense = BlockPlanRequest {
                    block_index: dense_block.block_idx,
                    kind: SublayerKind::DenseFfn,
                    ..req_moe
                };
                let dense_bytes = dense_impl.plan_bytes(&req_dense).expect("dense plan_bytes");
                assert!(dense_bytes.weights > 50 << 20);
                assert_eq!(dense_impl.state_layout(&req_dense).unwrap().len(), 0);
            }

            // 2) Full DAG dataflow checks across T = 1, 4, 8, 64, 256, 512 for BF16 & FP8.
            let mut arena = Arena::hbm(0x1001_6008_0000_0000, 26 << 30).unwrap();
            let moe_cfg_bf = MoeBlockConfig::from_block(&spec, moe_block).unwrap();
            let moe_cfg_f8 =
                MoeBlockConfig::from_block_with_precision(&spec, moe_block, DensePrecision::Fp8)
                    .unwrap();
            let dense_cfg_bf = DenseFfnConfig::from_block(&spec, dense_block).unwrap();
            let dense_cfg_f8 =
                DenseFfnConfig::from_block_with_precision(&spec, dense_block, DensePrecision::Fp8)
                    .unwrap();
            let mtp_cfg = MtpMoeConfig::from_spec(&spec, 0).unwrap();
            let head_plan = HeadWeightsPlan::from_spec(&spec).unwrap();

            let moe_w_bf = moe_cfg_bf
                .weights_plan
                .bind(arena.persistent(moe_cfg_bf.weights_plan.total_bytes, 4096).unwrap())
                .unwrap();
            let moe_w_f8 = moe_cfg_f8
                .weights_plan
                .bind(arena.persistent(moe_cfg_f8.weights_plan.total_bytes, 4096).unwrap())
                .unwrap();
            let dense_w_bf = dense_cfg_bf
                .weights_plan
                .bind(arena.persistent(dense_cfg_bf.weights_plan.total_bytes, 4096).unwrap())
                .unwrap();
            let dense_w_f8 = dense_cfg_f8
                .weights_plan
                .bind(arena.persistent(dense_cfg_f8.weights_plan.total_bytes, 4096).unwrap())
                .unwrap();
            let mtp_w = mtp_cfg
                .weights_plan
                .bind(arena.persistent(mtp_cfg.weights_plan.total_bytes, 4096).unwrap())
                .unwrap();
            let head_w = head_plan
                .bind(arena.persistent(head_plan.total_bytes, 4096).unwrap())
                .unwrap();
            let emb_w = arena.persistent(spec.vocab_size * spec.dim * 2, 4096).unwrap();

            let max_t = 1024u32;
            let s_bytes = u64::from(moe_cfg_bf.dim) * u64::from(moe_cfg_bf.num_streams) * u64::from(max_t) * 2;
            let r_bi_all = arena.persistent(s_bytes, 4096).unwrap();
            let r_pm_all = arena.persistent(s_bytes, 4096).unwrap();
            let r_out_all = arena.persistent(s_bytes, 4096).unwrap();
            let moe_sc_bytes = MoeScratchLayout::plan(&moe_cfg_bf, max_t)
                .unwrap()
                .total_bytes
                .max(MoeScratchLayout::plan(&moe_cfg_f8, max_t).unwrap().total_bytes)
                .max(MtpMoeScratchLayout::plan(&mtp_cfg, 8).unwrap().total_bytes);
            let moe_sc_all = arena.persistent(moe_sc_bytes, 4096).unwrap();
            let dense_sc_bytes = DenseFfnScratchLayout::plan(&dense_cfg_bf, max_t)
                .unwrap()
                .total_bytes
                .max(DenseFfnScratchLayout::plan(&dense_cfg_f8, max_t).unwrap().total_bytes);
            let dense_sc_all = arena.persistent(dense_sc_bytes, 4096).unwrap();
            let tok_ids_all = arena.persistent(u64::from(max_t) * 4, 4096).unwrap();
            let emb_sc_all = arena
                .persistent(u64::from(max_t) * u64::from(moe_cfg_bf.dim) * 2, 4096)
                .unwrap();
            let logits_t8 = arena
                .persistent(8 * u64::from(head_plan.vocab_size) * 4, 4096)
                .unwrap();
            let mtp_r0_all = arena.persistent(8 * u64::from(mtp_cfg.dim) * 2, 4096).unwrap();
            let mtp_r1_all = arena.persistent(8 * u64::from(mtp_cfg.dim) * 2, 4096).unwrap();
            let mtp_r2_all = arena.persistent(8 * u64::from(mtp_cfg.dim) * 2, 4096).unwrap();

            let data_buffers = [arena.backing()];
            let launch_buffers = [arena.backing(), code];
            let launcher =
                HostLauncher { buffers: &launch_buffers, code_base: code, auth: &auth };

            for t in [1u32, 4, 8, 64, 256, 512, 1024] {
                let st_len = u64::from(moe_cfg_bf.dim) * u64::from(moe_cfg_bf.num_streams) * u64::from(t) * 2;
                let r_bi = r_bi_all.subspan(0, st_len).unwrap();
                let r_pm = r_pm_all.subspan(0, st_len).unwrap();
                let r_out = r_out_all.subspan(0, st_len).unwrap();

                for (ptag, cfg, w) in [
                    ("BF16", &moe_cfg_bf, &moe_w_bf),
                    ("FP8", &moe_cfg_f8, &moe_w_f8),
                ] {
                    let mut nodes = Vec::new();
                    let done = emit_shortcut_moe(
                        &launcher, cfg, w, r_bi, r_pm, r_out, moe_sc_all, t, &[], &[], &mut nodes,
                    )
                    .unwrap_or_else(|e| panic!("{label} MoE-{ptag} T={t}: {e}"));
                    assert!(!done.is_empty());
                    check_dag(&nodes, &data_buffers, &format!("{label} MoE-{ptag} T={t}"));
                }

                for (ptag, cfg, w) in [
                    ("BF16", &dense_cfg_bf, &dense_w_bf),
                    ("FP8", &dense_cfg_f8, &dense_w_f8),
                ] {
                    let mut dnodes = Vec::new();
                    let _ = emit_dense_ffn(
                        &launcher, cfg, w, r_pm, r_out, dense_sc_all, t, &[], &mut dnodes,
                    )
                    .unwrap_or_else(|e| panic!("{label} Dense-{ptag} T={t}: {e}"));
                    check_dag(&dnodes, &data_buffers, &format!("{label} Dense-{ptag} T={t}"));
                }

                let mut enodes = Vec::new();
                let _ = emit_embed_and_wres_init(
                    &launcher,
                    head_plan.vocab_size,
                    head_plan.dim,
                    head_plan.num_streams,
                    t,
                    emb_w,
                    tok_ids_all.subspan(0, u64::from(t) * 4).unwrap(),
                    emb_sc_all.subspan(0, u64::from(t) * u64::from(moe_cfg_bf.dim) * 2).unwrap(),
                    r_bi,
                    &[],
                    &mut enodes,
                )
                .unwrap_or_else(|e| panic!("{label} Embed T={t}: {e}"));
                check_dag(&enodes, &data_buffers, &format!("{label} Embed T={t}"));
            }

            // 3) Single-stream MTP MoE checks (Nano shortcut_moe=true, Flash shortcut_moe=false).
            for t in [1u32, 4, 8] {
                let len = u64::from(t) * u64::from(mtp_cfg.dim) * 2;
                let mut mnodes = Vec::new();
                let _ = emit_mtp_moe(
                    &launcher,
                    &mtp_cfg,
                    &mtp_w,
                    mtp_r0_all.subspan(0, len).unwrap(),
                    mtp_r1_all.subspan(0, len).unwrap(),
                    mtp_r2_all.subspan(0, len).unwrap(),
                    moe_sc_all,
                    t,
                    &[],
                    &[],
                    &mut mnodes,
                )
                .unwrap_or_else(|e| panic!("{label} MTP MoE T={t}: {e}"));
                check_dag(&mnodes, &data_buffers, &format!("{label} MTP MoE T={t}"));
            }

            // 4) Final readout + norm + FP32 LM head chunk checks for T = 1 and T = 8.
            for t in [1u32, 8] {
                let st_len = u64::from(head_plan.dim) * u64::from(head_plan.num_streams) * u64::from(t) * 2;
                let r_fin = r_out_all.subspan(0, st_len).unwrap();
                let l_sub = logits_t8
                    .subspan(0, u64::from(t) * u64::from(head_plan.vocab_size) * 4)
                    .unwrap();
                let chunks = emit_final_head_chunks(
                    &launcher,
                    &head_plan,
                    &head_w,
                    spec.norm_eps as f32,
                    r_fin,
                    emb_sc_all,
                    l_sub,
                    t,
                )
                .unwrap_or_else(|e| panic!("{label} Head T={t}: {e}"));
                assert!(chunks.len() >= 2);
                for (ci, ch) in chunks.iter().enumerate() {
                    check_dag(ch, &data_buffers, &format!("{label} Head T={t} chunk {ci}"));
                }
            }
        }
    }

    /// Exhaustive host verification for `emit_embed_and_wres_init` across ALL widths `T = 1..=1024`
    /// on BOTH Nano (`dim=3072`) and Flash (`dim=5632`):
    /// - simulates the exact TPC box partition of `direct_df_embed_gaudi2.c` (`off[0]..off[0]+size[0]`)
    ///   and `nc_wres_init_gaudi2.c` (`off[0]..off[0]+sz[0]`, `off[1]..off[1]+sz[1]`),
    /// - proves every output row and `(block, row)` is written **exactly once** with **zero**
    ///   out-of-bounds reads or writes outside the output buffer,
    /// - proves `K::Embed` rejects the old buggy 2D launch `space_2d(dim / 128, rows)`.
    #[test]
    fn embed_and_wres_init_cover_every_row_1_to_1024_for_nano_and_flash() {
        use super::direct_kernels::{space_2d, KernelLauncher, K};
        use g2cf_exec::tpc::{IndexSpace, Launch};
        use std::cell::RefCell;

        struct RecordedLaunch {
            kernel: K,
            dims: Vec<Vec<u32>>,
            space: IndexSpace,
        }

        struct RecordingLauncher<'a> {
            inner: HostLauncher<'a>,
            log: RefCell<Vec<RecordedLaunch>>,
        }

        impl KernelLauncher for RecordingLauncher<'_> {
            fn launch(
                &self,
                kernel: K,
                views: &[(Span, &[u32])],
                scalars: &[u32],
                space: IndexSpace,
            ) -> Result<Launch, String> {
                let l = self.inner.launch(kernel, views, scalars, space)?;
                self.log.borrow_mut().push(RecordedLaunch {
                    kernel,
                    dims: views.iter().map(|&(_, d)| d.to_vec()).collect(),
                    space,
                });
                Ok(l)
            }
        }

        fn for_each_box(space: IndexSpace, mut f: impl FnMut([u32; 5], [u32; 5])) {
            let mut n = [1u32; 5];
            for d in 0..5 {
                assert!(space.grid[d] > 0 && space.box_size[d] > 0);
                n[d] = space.grid[d].div_ceil(space.box_size[d]);
            }
            for b4 in 0..n[4] {
                for b3 in 0..n[3] {
                    for b2 in 0..n[2] {
                        for b1 in 0..n[1] {
                            for b0 in 0..n[0] {
                                let bx = [b0, b1, b2, b3, b4];
                                let mut off = [0u32; 5];
                                let mut sz = [0u32; 5];
                                for d in 0..5 {
                                    off[d] = space.base[d] + bx[d] * space.box_size[d];
                                    let end = space.base[d] + space.grid[d];
                                    sz[d] = space.box_size[d].min(end - off[d]);
                                }
                                f(off, sz);
                            }
                        }
                    }
                }
            }
        }

        let auth = host_table(&DEFS, None).expect("host_table");
        let code = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
            .unwrap()
            .backing();
        let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
        let staged: Vec<_> = auth
            .iter()
            .enumerate()
            .map(|(i, k)| (code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap(), k))
            .collect();

        for (label, spec) in [
            ("Nano", nano_spec_for_tests()),
            ("Flash", flash_spec_for_tests()),
        ] {
            let head_plan = HeadWeightsPlan::from_spec(&spec).unwrap();
            let dim = head_plan.dim;
            let vocab = head_plan.vocab_size;
            let s = head_plan.num_streams;
            let nb = (dim / 128) as usize;
            let max_t = 1024u32;

            let mut arena = Arena::hbm(0x1001_6008_0000_0000, 8 << 30).unwrap();
            let emb_w = arena.persistent(u64::from(vocab) * u64::from(dim) * 2, 4096).unwrap();
            let tok_ids_all = arena.persistent(u64::from(max_t) * 4, 4096).unwrap();
            let emb_sc_all = arena.persistent(u64::from(max_t) * u64::from(dim) * 2, 4096).unwrap();
            let streams_all = arena
                .persistent(u64::from(max_t) * u64::from(s) * u64::from(dim) * 2, 4096)
                .unwrap();

            let data_buffers = [arena.backing()];
            let launch_buffers = [arena.backing(), code];
            let launcher = RecordingLauncher {
                inner: HostLauncher { buffers: &launch_buffers, code_base: code, auth: &auth },
                log: RefCell::new(Vec::new()),
            };

            // Negative regression check: old buggy 2D space `space_2d(dim / 128, rows)` MUST be rejected!
            for bad_t in [1u32, 24, 32, 44, 64, 1024] {
                let ids_sp = tok_ids_all.subspan(0, u64::from(bad_t) * 4).unwrap();
                let sc_sp = emb_sc_all.subspan(0, u64::from(bad_t) * u64::from(dim) * 2).unwrap();
                let bad_space = space_2d(dim / 128, bad_t).unwrap();
                let res = launcher.inner.launch(
                    K::Embed,
                    &[(emb_w, &[dim, vocab]), (ids_sp, &[bad_t]), (sc_sp, &[dim, bad_t])],
                    &[],
                    bad_space,
                );
                assert!(
                    res.is_err(),
                    "{label} T={bad_t}: K::Embed MUST reject buggy 2D space {bad_space:?}"
                );
            }

            // Exhaustive coverage check over EVERY width 1..=1,024.
            for t in 1..=max_t {
                launcher.log.borrow_mut().clear();
                let ids_sp = tok_ids_all.subspan(0, u64::from(t) * 4).unwrap();
                let sc_sp = emb_sc_all.subspan(0, u64::from(t) * u64::from(dim) * 2).unwrap();
                let st_sp = streams_all
                    .subspan(0, u64::from(t) * u64::from(s) * u64::from(dim) * 2)
                    .unwrap();
                let mut nodes = Vec::new();
                let _ = emit_embed_and_wres_init(
                    &launcher, vocab, dim, s, t, emb_w, ids_sp, sc_sp, st_sp, &[], &mut nodes,
                )
                .unwrap_or_else(|e| panic!("{label} T={t}: emit_embed_and_wres_init failed: {e}"));

                let log = launcher.log.borrow();
                assert_eq!(log.len(), 2, "{label} T={t}: expected 2 launches");
                assert_eq!(log[0].kernel, K::Embed);
                assert_eq!(log[1].kernel, K::NcWresInit);

                // 1) Simulate `direct_df_embed_gaudi2.c`: walks `r in off[0]..off[0]+size[0]`,
                //    loops `c in (0..width).step_by(128)` internally, ignores dims 1..4.
                let emb_sp = log[0].space;
                assert_eq!(
                    emb_sp.grid,
                    [t, 1, 1, 1, 1],
                    "{label} T={t}: Embed grid must be 1D [T,1,1,1,1], got {:?}",
                    emb_sp.grid
                );
                assert_eq!(log[0].dims[1], vec![t]);
                assert_eq!(log[0].dims[2], vec![dim, t]);
                let mut row_writes = vec![0u32; t as usize];
                for_each_box(emb_sp, |off, sz| {
                    assert_eq!((off[1], off[2], off[3], off[4]), (0, 0, 0, 0));
                    assert_eq!((sz[1], sz[2], sz[3], sz[4]), (1, 1, 1, 1));
                    for r in off[0]..(off[0] + sz[0]) {
                        assert!(
                            r < t,
                            "{label} T={t}: Embed OOB read/write at row {r} >= {t}"
                        );
                        row_writes[r as usize] += 1;
                    }
                });
                assert!(
                    row_writes.iter().all(|&c| c == 1),
                    "{label} T={t}: Embed did not write every row 0..{t} exactly once"
                );

                // 2) Simulate `nc_wres_init_gaudi2.c`: walks `t in off[1]..off[1]+sz[1]`,
                //    `b in off[0]..off[0]+sz[0]`, broadcasting to all `S` streams.
                let init_sp = log[1].space;
                assert_eq!(init_sp.grid, [dim / 128, t, 1, 1, 1]);
                let mut cell_writes = vec![0u32; nb * (t as usize)];
                for_each_box(init_sp, |off, sz| {
                    for row in off[1]..(off[1] + sz[1]) {
                        assert!(row < t, "{label} T={t}: NcWresInit OOB row {row} >= {t}");
                        for blk in off[0]..(off[0] + sz[0]) {
                            assert!(
                                (blk as usize) < nb,
                                "{label} T={t}: NcWresInit OOB block {blk} >= {nb}"
                            );
                            cell_writes[(row as usize) * nb + (blk as usize)] += 1;
                        }
                    }
                });
                assert!(
                    cell_writes.iter().all(|&c| c == 1),
                    "{label} T={t}: NcWresInit did not write every (block, row) exactly once"
                );

                // Full DAG compilation check on boundary & canonical widths.
                if matches!(t, 1 | 2 | 4 | 8 | 23 | 24 | 25 | 32 | 43 | 44 | 45 | 64 | 256 | 512 | 1024) {
                    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
                    Dag::new_tiled_mixed_pipeline(&nodes, &data_buffers, commands, &staged, &pool)
                        .unwrap_or_else(|e| panic!("{label} Embed+WresInit DAG T={t}: {e:?}"));
                }
            }
        }
    }
}

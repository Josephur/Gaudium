//! Tests of a card stage: which programs it prepares, and what its tiles leave behind.

use super::*;
use crate::engine::direct_abi::{host_kernel, host_table};
use crate::engine::nemochonk::cards::pci::PciAddr;
use crate::engine::nemochonk::cards::stage_loader::{FormatVars, StageFormats};
use crate::engine::nemochonk::experts::direct_kernels::HostLauncher;
use crate::engine::nemochonk::sparse::DSA_SINGLE_STAGE_MAX;
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use g2cf_exec::{
    arena::Arena,
    packets::{dag::Dag, SyncPool},
    runtime::dag::MAX_STOCK_SHARED_BYTES,
    tpc::KERNEL_BYTES,
};

#[test]
fn prewarm_matches_served_tile_outputs() {
    assert_eq!(tile_outputs(false, false), (false, false));
    assert_eq!(tile_outputs(false, true), (false, false));
    assert_eq!(tile_outputs(true, false), (true, false));
    assert_eq!(tile_outputs(true, true), (true, true));
}

fn expert_tile(
    rows: u32,
    blocks: std::ops::Range<usize>,
) -> (PrefillProgramKey, CachedPrefillProgram, Vec<WideMoeCacheKey>) {
    use super::super::prefill_cache::{
        PlannedPrefillDag, PlannedStagePrefill, PrefillCtrlLayout, PrefillDagKind, WideMoeStepSpec,
    };

    let mut sc = ScratchBump::new(Arena::hbm(0x1001_60fa_0000_0000, 1 << 20).unwrap().backing());
    let ctrl = PrefillCtrlLayout::allocate(&mut sc, rows, None).unwrap();
    let streams = [sc.alloc(4096).unwrap(), sc.alloc(4096).unwrap(), sc.alloc(4096).unwrap()];
    let work_base = sc.remaining_span().unwrap();
    let tile = PrefillProgramKey {
        full_only: false,
        lane: 0, sub_rows: rows, border_row_offset: 0, ctx_bucket: 2048, state_parity: 0,
        conv_slot_in: 0, want_all_hidden: true, want_last_row_head: true,
        expert_class: ExpertClass::Reading,
    };
    let mut keys = Vec::new();
    let mut steps = Vec::new();
    for (i, block_idx) in blocks.enumerate() {
        let [a, b, c] = [streams[i % 3], streams[(i + 1) % 3], streams[(i + 2) % 3]];
        steps.push(WideMoeStepSpec {
            stage_block_idx: i, block_idx, r_block_in: a, r_post_mixer: b, r_out: c, work_base,
        });
        keys.push(wide_moe_key(block_idx, rows, tile.expert_class, [a, b, c, work_base]));
    }
    let dags = steps.into_iter().map(|step| PlannedPrefillDag::of(PrefillDagKind::WideMoe(step), vec![], vec![]));
    let plan = PlannedStagePrefill {
        ctrl, dags: dags.collect(), next_conv_slot: 0,
        all_hidden: None, last_head: None, block_work: work_base, total_nodes: 0,
    };
    let program = CachedPrefillProgram::alone(plan, tile, Vec::new());
    (tile, program, keys)
}

#[test]
fn expert_coverage_preserves_alternating_tiles_across_stage_sizes() {
    let flight = SramFlightGuard::new();
    for (start, count, capacity, full, short, tail) in [
        (0, 28, 64, 1024, 31, 880),
        (17, 9, 19, 512, 27, 176),
        (36, 1, 2, 256, 7, 64),
    ] {
        let mut wide = PreparedProgramCache::new(capacity);
        let mut tiles = PreparedProgramCache::new(2);
        let mut released = Vec::new();
        let blocks = start..start + count;
        let (a, pa, first) = expert_tile(full, blocks.clone());
        let (_, _, cold) = expert_tile(short, blocks.clone());
        let (b, pb, last) = expert_tile(tail, blocks);
        tiles.try_insert_miss(a, pa, &[], |_| unreachable!()).ok().unwrap();
        for set in [&first, &cold] {
            for &k in set {
                cache_wide_moe(&mut wide, &tiles, &flight, k, k, |_| unreachable!()).unwrap();
            }
        }
        tiles.try_insert_miss(b, pb, &[], |_| unreachable!()).ok().unwrap();
        for &k in &last {
            cache_wide_moe(&mut wide, &tiles, &flight, k, k, |v| released.push(v)).unwrap();
        }
        assert_eq!(released, cold[..3 * count - capacity]);
        for _ in 0..3 {
            for k in first.iter().chain(&last) {
                assert_eq!(wide.get_hit(k), Some(k));
            }
        }
        assert_eq!(wide.stats().misses, (3 * count) as u64);
        assert_eq!(tiles.stats().hits, 0);
        assert_eq!(wide.pinned_count(), 0);
        // A new uncached width must retain a full pass even when both tiles have coverage.
        for &k in &cold {
            if wide.get_hit(&k).is_none() {
                cache_wide_moe(&mut wide, &tiles, &flight, k, k, |v| released.push(v)).unwrap();
            }
        }
        assert!(cold.iter().all(|k| wide.contains(k)));
    }
}

/// 250,000 tokens ended in tiles of 143 rows and of one row. The 8K prompt after them found 20 of
/// the 28 experts of full tiles gone and spent 1.2 s on them.
#[test]
fn the_rest_of_a_prompt_leaves_the_experts_of_full_tiles() {
    let flight = SramFlightGuard::new();
    let mut wide = PreparedProgramCache::new(64);
    let mut tiles = PreparedProgramCache::new(2);
    let (tile, program, full) = expert_tile(1024, 0..28);
    tiles.try_insert_miss(tile, program, &[], |_| unreachable!()).ok().unwrap();
    let mut released = Vec::new();
    for rows in [1024, 143, 1, 1013, 762] {
        let (_, _, keys) = expert_tile(rows, 0..28);
        for &k in &keys {
            if wide.get_hit(&k).is_none() {
                cache_wide_moe(&mut wide, &tiles, &flight, k, k, |v| released.push(v)).unwrap();
            }
        }
        assert!(keys.iter().chain(&full).all(|k| wide.contains(k)), "{rows} rows");
        assert!(wide.stats().entries <= 64);
    }
    assert_eq!(released.len(), 5 * 28 - 64);
    assert_eq!(released.iter().collect::<BTreeSet<_>>().len(), released.len());
}

#[test]
fn expert_coverage_uses_exact_spans_and_respects_writing_order() {
    let flight = SramFlightGuard::new();
    let (tile, program, keys) = expert_tile(512, 9..11);
    let mut tiles = PreparedProgramCache::new(1);
    tiles.try_insert_miss(tile, program, &[], |_| unreachable!()).ok().unwrap();
    let a = keys[0];
    for other in [
        WideMoeCacheKey { scratch_addr: a.scratch_addr + 256, ..a },
        WideMoeCacheKey { r_out_addr: a.r_block_in_addr, ..a },
        WideMoeCacheKey { r_block_in_addr: a.r_out_addr, ..a },
        WideMoeCacheKey { r_post_mixer_addr: a.r_out_addr, ..a },
        WideMoeCacheKey { block_idx: 0, ..a },
    ] {
        for class in [ExpertClass::Reading, ExpertClass::Writing] {
            let mut wide = PreparedProgramCache::new(2);
            let incoming = WideMoeCacheKey { expert_class: class, ..keys[1] };
            let mut released = Vec::new();
            for k in [a, other, incoming] {
                cache_wide_moe(&mut wide, &tiles, &flight, k, k, |v| released.push(v)).unwrap();
            }
            assert_eq!(released, [if class == ExpertClass::Reading { other } else { a }]);
        }
    }
}

/// Stock SRAM completion depth opened by `DagSession::open_stock_sram` (`compute1 depth=128`).
const STOCK_COMPLETION_DEPTH: u32 = 128;
const STOCK_SHARED_PAGES: usize = (MAX_STOCK_SHARED_BYTES / 4096) as usize;

fn check_compute_dag_with_buffers(
    nodes: Vec<Node>,
    buffers: &[Span],
    reuse: &[Span],
    tag: &str,
) {
    assert!(
        !nodes
            .iter()
            .any(|n| matches!(n.op, Operation::Edma(_) | Operation::CompactMme(_))),
        "{tag}: compute DAG must not contain Edma/CompactMme"
    );
    let mut uniq = Vec::new();
    let mut seen = BTreeSet::new();
    for &r in reuse {
        if seen.insert((r.address(), r.bytes())) {
            uniq.push(r);
        }
    }
    let wired = Dag::with_tiled_reuse(nodes, buffers, &uniq)
        .unwrap_or_else(|e| panic!("{tag}: with_tiled_reuse failed: {e:?}"));
    let pages = Dag::tiled_window_pages(&wired, &uniq, STOCK_COMPLETION_DEPTH)
        .unwrap_or_else(|e| panic!("{tag}: tiled_window_pages(depth=128) failed: {e:?}"));
    assert!(pages > 0, "{tag}: zero command pages");
    assert!(
        pages < STOCK_SHARED_PAGES,
        "{tag}: {pages} command pages >= stock shared pool {STOCK_SHARED_PAGES}"
    );
}

fn check_compute_dag(nodes: Vec<Node>, backing: Span, reuse: &[Span], tag: &str) {
    check_compute_dag_with_buffers(nodes, &[backing], reuse, tag);
}

fn check_edma_dag(nodes: &[Node], backing: Span, tag: &str) {
    assert!(!nodes.is_empty(), "{tag}: empty EDMA DAG");
    assert!(
        nodes.iter().all(|n| matches!(n.op, Operation::Edma(_))),
        "{tag}: EDMA DAG must contain only Edma nodes"
    );
    let commands = Arena::hbm(0x1001_60fc_5000_0000, 16 << 20).unwrap().backing();
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    let dag = Dag::new(nodes, &[backing], commands, &[], &pool)
        .unwrap_or_else(|e| panic!("{tag}: Dag::new(EDMA) failed: {e:?}"));
    assert!(
        dag.increments() < STOCK_COMPLETION_DEPTH,
        "{tag}: EDMA DAG increments {} >= {STOCK_COMPLETION_DEPTH}",
        dag.increments()
    );
}

fn lower_pinned_node_with_owned(
    p: &Pinned,
    tensors: &[Tensor],
    scalars: &[u32],
    owned: &[Span],
    code: Span,
    slots: &mut BTreeMap<&'static str, usize>,
) -> Operation {
    let next = slots.len();
    let slot = *slots.entry(p.file).or_insert(next);
    let k = host_kernel(p.spec, None, None).unwrap();
    let win = code
        .subspan(slot as u64 * KERNEL_BYTES, KERNEL_BYTES)
        .unwrap();
    let launch = k
        .launch(owned, win, tensors, scalars, p.space, Cache::Prefetch)
        .unwrap_or_else(|e| panic!("host launch {}: {e:?}", p.file));
    Operation::Tpc(launch)
}

fn lower_pinned_node(
    p: &Pinned,
    tensors: &[Tensor],
    scalars: &[u32],
    backing: Span,
    code: Span,
    slots: &mut BTreeMap<&'static str, usize>,
) -> Operation {
    lower_pinned_node_with_owned(p, tensors, scalars, &[backing, code], code, slots)
}

#[test]
fn two_card_flash_tails_use_only_legal_matrix_stacks() {
    let spec = flash_spec_for_tests();
    let full = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    let (local, _) = full.head_shard(1, 2).unwrap();
    assert_eq!(local.heads, 20);
    assert!(GdpTile::new(local, 208).is_err());
    for width in 1..=1024 {
        for pos in [0, 7, 16, 31] {
            for can_pad in [false, true] {
                let mut covered = 0;
                for chunk in plan_gdp_subchunks(local, pos, width, can_pad) {
                    let (off, rows, valid) = match chunk {
                        GdpSubChunk::Grid { off, rows, .. } => (off, 0, rows),
                        GdpSubChunk::WideFull { off, rows, .. } => (off, rows, rows),
                        GdpSubChunk::WidePadded { off, padded_rows, valid_rows, .. } => {
                            (off, padded_rows, valid_rows)
                        }
                    };
                    assert_eq!(off, covered);
                    if rows > 0 {
                        GdpTile::new(local, rows).unwrap();
                    }
                    covered += valid;
                }
                assert_eq!(covered, width);
            }
        }
    }
}

/// Plans ALL prompt widths `1..=1,024` (including `T = 27`, `T = 32`, `T = 256`, `T = 1,024`,
/// plus unaligned continuations `start_pos = 0..31`) for BOTH Nano (1 card, 1M ctx) and Flash
/// (4 cards, 1M ctx) through the EXACT stock-SRAM profile that card workers open (`depth = 128`,
/// shared `46 MiB` transient SRAM arena, `lower_indexer_sram_stream` at 1M, 32-row/256-wave
/// ping-pong `lower_sparse_attention_tiled`, padded `T=27` & `4x256` `T=1,024` `GdpTile`,
/// chunked Shortcut MoE, chunked Head, and MTP).
#[test]
fn stock_profile_plans_all_prompt_widths_1_to_1024_for_nano_and_flash() {
    let spec = nano_spec_for_tests();
    let geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
    // 1. Exhaustively verify segment & GDP sub-chunk planning for every width T = 1..=1,024.
    for width in 1u32..=1024 {
        for chunk_limit in [64u32, 256, 1024, width] {
            for start_pos in [0u64, u64::from(width % 32)] {
                let mut pos = start_pos;
                let mut covered = 0u32;
                while covered < width {
                    let chunk = (width - covered).min(chunk_limit);
                    let segs = plan_stage_segments(pos, chunk, STAGE_MAX_WIDE_SUB_ROWS);
                    assert_eq!(segs.len(), 1, "chunk={chunk} <= 1024 must be 1 segment!");
                    let (cur_pos, sub_rows, use_wide) = segs[0];
                    assert_eq!((cur_pos, sub_rows), (pos, chunk));
                    assert_eq!(use_wide, sub_rows >= GDP_CHUNK_TOKENS);
                    for can_pad in [false, true] {
                        let subs = plan_gdp_subchunks(geom, cur_pos, sub_rows, can_pad);
                        let mut off_chk = 0u32;
                        for &sc in &subs {
                            match sc {
                                GdpSubChunk::Grid { off, pos: p, rows } => {
                                    assert_eq!(off, off_chk);
                                    assert_eq!(p, cur_pos + u64::from(off));
                                    assert!((1..=GDP_CHUNK_TOKENS).contains(&rows));
                                    off_chk += rows;
                                }
                                GdpSubChunk::WideFull { off, pos: p, rows } => {
                                    assert_eq!(off, off_chk);
                                    assert_eq!(p, cur_pos + u64::from(off));
                                    assert_eq!(p % u64::from(GDP_CHUNK_TOKENS), 0);
                                    assert!(
                                        rows >= GDP_CHUNK_TOKENS
                                            && rows <= GDP_MAX_WIDE_TILE_ROWS
                                            && rows % GDP_CHUNK_TOKENS == 0
                                    );
                                    off_chk += rows;
                                }
                                GdpSubChunk::WidePadded {
                                    off,
                                    pos: p,
                                    valid_rows,
                                    padded_rows,
                                } => {
                                    assert!(can_pad);
                                    assert_eq!(off, off_chk);
                                    assert_eq!(p, cur_pos + u64::from(off));
                                    assert_eq!(p % u64::from(2 * GDP_CHUNK_TOKENS), 0);
                                    assert!(
                                        valid_rows > GDP_CHUNK_TOKENS
                                            && valid_rows < padded_rows
                                            && padded_rows <= GDP_MAX_WIDE_TILE_ROWS
                                            && padded_rows % GDP_CHUNK_TOKENS == 0
                                    );
                                    // Verify gdp_last local parity matches global chunk parity!
                                    assert_eq!(
                                        ((valid_rows >> 4) & 1) as u64,
                                        ((p + u64::from(valid_rows)) >> 4) & 1
                                    );
                                    off_chk += valid_rows;
                                }
                            }
                        }
                        assert_eq!(off_chk, sub_rows);
                        let alloc = gdp_subchunks_alloc_rows(&subs, sub_rows);
                        assert!(alloc >= sub_rows && alloc <= sub_rows + GDP_CHUNK_TOKENS);
                    }
                    pos += u64::from(chunk);
                    covered += chunk;
                }
                assert_eq!(covered, width);
            }
        }
    }
    // T=27 must NOT split into 16+11: one segment, one padded GdpTile(32)+GdpTileEnd!
    assert_eq!(
        plan_stage_segments(0, 27, STAGE_MAX_WIDE_SUB_ROWS),
        vec![(0, 27, true)]
    );
    assert_eq!(
        plan_gdp_subchunks(geom, 0, 27, true),
        vec![GdpSubChunk::WidePadded {
            off: 0,
            pos: 0,
            valid_rows: 27,
            padded_rows: 32,
        }]
    );
    assert_eq!(
        plan_stage_segments(0, 32, STAGE_MAX_WIDE_SUB_ROWS),
        vec![(0, 32, true)]
    );
    assert_eq!(
        plan_stage_segments(0, 1024, STAGE_MAX_WIDE_SUB_ROWS),
        vec![(0, 1024, true)]
    );
    assert_eq!(plan_gdp_subchunks(geom, 0, 1024, true).len(), 4);
    // Speculative verify (`snapshot_for_rollback`) crossing a 16-token boundary stays unsplit.
    for (start_pos, rows) in [(13u64, 4u32), (14, 4), (15, 4), (15, 5), (16, 4), (30, 8)] {
        assert_eq!(
            plan_stage_segments_for(start_pos, rows, STAGE_MAX_WIDE_SUB_ROWS, true),
            vec![(start_pos, rows, false)]
        );
    }

    // 2. Compile EVERY compute & EDMA DAG of DirectStageBackend under stock SRAM (depth=128)
    //    with border_rows = 1,024 and full 1,048,576 context for BOTH Nano (1 card) and Flash (4 cards).
    let n2_auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let n2_code = Arena::hbm(0x1001_60f8_0000_0000, n2_auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, 64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_full =
        Arena::sram(g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES)
            .unwrap();
    let sram_arena = sram_full
        .backing()
        .subspan(0, DSA_SRAM_ARENA_BYTES)
        .unwrap();
    let mut n3_slots: BTreeMap<&'static str, usize> = BTreeMap::new();

    for (label, spec, n_cards, max_ctx) in [
        ("Nano", nano_spec_for_tests(), 1usize, 1_048_576u64),
        ("Flash", flash_spec_for_tests(), 4usize, 1_048_576u64),
    ] {
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let state_opts = spec.default_state_opts(max_ctx, 1);
        let border_rows = STAGE_MAX_WIDE_SUB_ROWS;
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 16,
                tile_rows: border_rows,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            budgets,
        )
        .unwrap_or_else(|e| panic!("{label} placement request (1M, T=1024): {e}"));
        let placement = plan_placement(&req).unwrap_or_else(|e| panic!("{label} placement (1M, T=1024): {e}"));

        let gdp_geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).unwrap();
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();
        let mtp_geom = DsaGeometry::from_spec(
            &spec,
            &spec.mtp.as_ref().unwrap().dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();

        let mut stages_to_check = vec![0usize];
        if n_cards > 1 {
            stages_to_check.push(n_cards - 1);
        }
        for &rank in &stages_to_check {
            let arena = StageArenaPlan::plan(
                &spec,
                &placement,
                &placement.stages[rank],
                state_opts,
                border_rows,
                2,
                16,
            )
            .unwrap_or_else(|e| panic!("{label} stage {rank} arena (1M, T=1024): {e}"));
            let backing = Arena::hbm(0x1001_6008_0000_0000, arena.total_hbm_bytes)
                .unwrap()
                .backing();
            let launcher = HostLauncher {
                buffers: &[backing, n2_code],
                code_base: n2_code,
                auth: &n2_auth,
            };
            let state_span = arena.state_arena.bind(backing).unwrap();
            let lspan = arena.lane_state.lane_span(state_span, 0).unwrap();
            let bound_lane = arena.lane_state.bind_lane(lspan).unwrap();
            let scratch_base = arena.scratch.bind(backing).unwrap();

            let d = spec.dim as u32;
            let s = spec.wide_residual.num_residuals as u32;
            let vocab = spec.vocab_size as u32;
            let norm_eps = spec.norm_eps as f32;
            let max_forget = spec.wide_residual.max_forget as f32;
            let row_stream_bytes = u64::from(d) * u64::from(s) * 2;

            let gdp_blk = arena
                .blocks
                .iter()
                .find(|b| matches!(b.mixer, MixerWeightsPlan::Gdp(_)));
            let sparse_blk = arena
                .blocks
                .iter()
                .find(|b| matches!(b.mixer, MixerWeightsPlan::SparseMqa(ref sp) if sp.indexer.is_some()));
            let dense_blk = arena
                .blocks
                .iter()
                .find(|b| matches!(b.ffn, FfnWeightsPlan::Dense(_)));
            let moe_blk = arena
                .blocks
                .iter()
                .find(|b| matches!(b.ffn, FfnWeightsPlan::ShortcutMoe(_)));

            for &(cur_pos, sub_rows) in &[
                (0u64, 1u32),
                (0, 11),
                (0, 16),
                (0, 27),
                (16, 27),
                (0, 32),
                (0, 64),
                (0, 256),
                (0, 1024),
            ] {
                let tag = format!("{label}/s{rank}/pos={cur_pos}/rows={sub_rows}");
                let mut sc = ScratchBump::new(scratch_base);
                let s_toks = sc.alloc(u64::from(sub_rows) * 4).unwrap();
                let s_emb_tmp = sc.take(d, sub_rows, 2).unwrap();
                let st_a = sc.take(d * s, sub_rows, 2).unwrap();
                let st_b = sc.take(d * s, sub_rows, 2).unwrap();
                let st_c = sc.take(d * s, sub_rows, 2).unwrap();
                let s_out_pos = sc.take(dsa_geom.topk, sub_rows, 4).unwrap();
                let block_work = sc.remaining_span().unwrap();

                // Embed + WResInit (stage 0).
                if rank == 0 {
                    let emb = arena.tok_embeddings.unwrap().bind(backing).unwrap();
                    let mut nodes = Vec::new();
                    emit_embed_and_wres_init(
                        &launcher, vocab, d, s, sub_rows, emb, s_toks, s_emb_tmp, st_a, &[],
                        &mut nodes,
                    )
                    .unwrap();
                    check_compute_dag(nodes, backing, &[], &format!("{tag}/embed"));
                }

                // GDP mixer (padded T=27, unaligned pos=16 T=27, 4x256 T=1024, and decode T=1).
                if let Some(blk) = gdp_blk {
                    let MixerWeightsPlan::Gdp(gp) = &blk.mixer else { unreachable!() };
                    let gw = gp
                        .bind(backing.subspan(blk.mixer_slice.offset, gp.total_bytes).unwrap())
                        .unwrap();
                    let bg = bound_lane.gdp[0];
                    let h = gdp_geom.heads;
                    let conv_dim = gdp_geom.conv_channels;
                    let out_dim = h * GDP_DV;
                    let subs = plan_gdp_subchunks(gdp_geom, cur_pos, sub_rows, true);
                    let alloc_rows = gdp_subchunks_alloc_rows(&subs, sub_rows);

                    let mut gsc = ScratchBump::new(block_work);
                    let s_slot_gate = gsc.alloc(8).unwrap();
                    let s_slot_full = gsc.alloc(8).unwrap();
                    let s_slot_pad = gsc.alloc(8).unwrap();
                    let s_cur = gsc.alloc(8).unwrap();
                    let s_val = gsc.alloc(8).unwrap();
                    let s_h = gsc.take(d, sub_rows, 2).unwrap();
                    let s_qkv = gsc.take(conv_dim, alloc_rows, 2).unwrap();
                    let s_z = gsc.take(out_dim, sub_rows, 2).unwrap();
                    let s_dec = gsc.take(gp.decay_pad_rows, alloc_rows, 2).unwrap();
                    let s_beta_in = gsc.take(gp.beta_pad_rows, alloc_rows, 2).unwrap();
                    let s_eg = gsc.take(64, alloc_rows, 4).unwrap();
                    let s_beta = gsc.take(64, GDP_HOUSEHOLDER * alloc_rows, 4).unwrap();
                    let s_o = gsc.take(GDP_DV, h * alloc_rows, 4).unwrap();
                    let s_core = gsc.take(out_dim, sub_rows, 2).unwrap();
                    let s_u = gsc.take(d, sub_rows, 2).unwrap();
                    let s_state_tmp = gsc.alloc(bg.state_slot(0).unwrap().bytes()).unwrap();
                    let loop_mark = gsc;
                    let cs_in = bg.conv_slot(0).unwrap();
                    let cs_out = bg.conv_slot(1).unwrap();

                    let mut n1 = Vec::new();
                    let n_rn = emit_wres_read_norm(
                        &launcher, d, s, sub_rows, norm_eps, st_a, gw.mixer_read_logit,
                        gw.mixer_norm_w, s_h, &[], &mut n1,
                    )
                    .unwrap();
                    emit_bf16_nk_rows(sub_rows, d, conv_dim, [s_h, gw.wqkv, s_qkv.subspan(0, u64::from(conv_dim) * u64::from(sub_rows) * 2).unwrap()], &[n_rn], &mut n1).unwrap();
                    emit_bf16_nk_rows(sub_rows, d, out_dim, [s_h, gw.wo_gate, s_z], &[n_rn], &mut n1).unwrap();
                    emit_bf16_nk_rows(sub_rows, d, gp.decay_pad_rows, [s_h, gw.w_decay_pad, s_dec.subspan(0, u64::from(gp.decay_pad_rows) * u64::from(sub_rows) * 2).unwrap()], &[n_rn], &mut n1).unwrap();
                    emit_bf16_nk_rows(sub_rows, d, gp.beta_pad_rows, [s_h, gw.w_beta_pad, s_beta_in.subspan(0, u64::from(gp.beta_pad_rows) * u64::from(sub_rows) * 2).unwrap()], &[n_rn], &mut n1).unwrap();
                    check_compute_dag(n1, backing, &[], &format!("{tag}/gdp_step1"));

                    let qkv_rb = u64::from(conv_dim) * 2;
                    let eg_rb = 64 * 4;
                    let bt_rb = 64 * u64::from(GDP_HOUSEHOLDER) * 4;
                    let o_rb = u64::from(out_dim) * 4;
                    let z_rb = u64::from(out_dim) * 2;
                    for (ci, &chunk) in subs.iter().enumerate() {
                        let mut sub_sc = loop_mark;
                        let mut steps = Vec::new();
                        let mut reuse_spans = Vec::new();
                        if ci == 0 {
                            steps.push(lower_gate_strided(
                                gdp_geom, alloc_rows, gp.decay_pad_rows, gp.beta_pad_rows,
                                s_dec, s_beta_in, gw.a_log, gw.dt_bias, s_slot_gate, s_eg, s_beta,
                            ).unwrap());
                        }
                        let (post_off, post_rows) = match chunk {
                            GdpSubChunk::Grid { off, rows, .. }
                            | GdpSubChunk::WideFull { off, rows, .. }
                            | GdpSubChunk::WidePadded { off, valid_rows: rows, .. } => (off, rows),
                        };
                        match chunk {
                            GdpSubChunk::Grid { off, rows, .. } => {
                                let s_q = sub_sc.take(GDP_DK, h * rows, 4).unwrap();
                                let s_k = sub_sc.take(GDP_DK, GDP_HOUSEHOLDER * h * rows, 4).unwrap();
                                let s_v = sub_sc.take(GDP_DV, GDP_HOUSEHOLDER * h * rows, 4).unwrap();
                                let kp = bg.kp.unwrap();
                                let p = bg.p.unwrap();
                                steps.push(lower_prep(
                                    gdp_geom, rows,
                                    s_qkv.subspan(u64::from(off) * qkv_rb, u64::from(rows) * qkv_rb).unwrap(),
                                    gw.conv_w, cs_in, s_slot_full, s_q, s_k, s_v, cs_out,
                                ).unwrap());
                                steps.push(lower_grid(
                                    gdp_geom, rows, 1, bg.slots, s_q, s_k, s_v,
                                    s_eg.subspan(u64::from(off) * eg_rb, u64::from(rows) * eg_rb).unwrap(),
                                    s_beta.subspan(u64::from(off) * bt_rb, u64::from(rows) * bt_rb).unwrap(),
                                    s_cur.subspan(0, 4).unwrap(), s_val.subspan(0, 4).unwrap(),
                                    bg.state, kp, p,
                                    s_o.subspan(u64::from(off) * o_rb, u64::from(rows) * o_rb).unwrap(),
                                ).unwrap());
                                reuse_spans.extend([bg.state, kp, p]);
                            }
                            GdpSubChunk::WideFull { off, rows, .. }
                            | GdpSubChunk::WidePadded { off, padded_rows: rows, .. } => {
                                let is_pad = matches!(chunk, GdpSubChunk::WidePadded { .. });
                                let chunks = rows / GDP_CHUNK_TOKENS;
                                let s_prep_y = sub_sc.take(GDP_DK, rows * 4 * h, 4).unwrap();
                                let s_kq = sub_sc.take(GDP_DK, 64 * h * chunks, 4).unwrap();
                                let s_vj = sub_sc.take(GDP_DV, 64 * h * chunks, 4).unwrap();
                                let tile = GdpTile::new(gdp_geom, rows).unwrap().apart();
                                let s_tw = sub_sc.alloc(tile.work_bytes()).unwrap();
                                let s_from = bg.state_slot(0).unwrap();
                                let s_to = if ci % 2 == 0 { s_state_tmp } else { bg.state_slot(1).unwrap() };
                                let slot_sp = if is_pad { s_slot_pad } else { s_slot_full };
                                let end = is_pad.then(|| GdpTileEnd {
                                    slot: s_slot_pad,
                                    kp: bg.kp.unwrap(),
                                    p: bg.p.unwrap(),
                                });
                                steps.extend(lower_prepj_wide(
                                    gdp_geom, rows,
                                    s_qkv.subspan(u64::from(off) * qkv_rb, u64::from(rows) * qkv_rb).unwrap(),
                                    gw.conv_w, cs_in, slot_sp, s_prep_y, s_kq, s_vj, cs_out,
                                ).unwrap());
                                steps.extend(tile.lower(
                                    &GdpTileLayer {
                                        kq: s_kq, v: s_vj,
                                        eg: s_eg.subspan(u64::from(off) * eg_rb, u64::from(rows) * eg_rb).unwrap(),
                                        beta: s_beta.subspan(u64::from(off) * bt_rb, u64::from(rows) * bt_rb).unwrap(),
                                        from: s_from, to: s_to,
                                        o: s_o.subspan(u64::from(off) * o_rb, u64::from(rows) * o_rb).unwrap(),
                                        end,
                                    },
                                    s_tw,
                                ).unwrap());
                            }
                        }
                        steps.push(lower_post(
                            gdp_geom, post_rows, out_dim, 0,
                            s_o.subspan(u64::from(post_off) * o_rb, u64::from(post_rows) * o_rb).unwrap(),
                            s_z.subspan(u64::from(post_off) * z_rb, u64::from(post_rows) * z_rb).unwrap(),
                            gw.o_norm,
                            s_core.subspan(u64::from(post_off) * z_rb, u64::from(post_rows) * z_rb).unwrap(),
                        ).unwrap());
                        let preds = gdp_dag_predecessors(&steps, &[]).unwrap();
                        let gnodes: Vec<Node> = steps
                            .iter()
                            .enumerate()
                            .map(|(i, st)| Node {
                                op: match st {
                                    GdpStep::Product(op) => op.clone(),
                                    GdpStep::Kernel(p, t, s) => {
                                        lower_pinned_node(p, t, s, backing, n3_code, &mut n3_slots)
                                    }
                                },
                                after: preds[i].clone(),
                            })
                            .collect();
                        check_compute_dag(gnodes, backing, &reuse_spans, &format!("{tag}/gdp_sub{ci}"));
                    }

                    if sub_rows <= 16 {
                        let side = bg.conv_side();
                        if side >= sub_rows {
                            let mut psc = loop_mark;
                            let s_q = psc.take(GDP_DK, h * sub_rows, 4).unwrap();
                            let s_k = psc.take(GDP_DK, GDP_HOUSEHOLDER * h * sub_rows, 4).unwrap();
                            let s_v = psc.take(GDP_DV, GDP_HOUSEHOLDER * h * sub_rows, 4).unwrap();
                            let kp = bg.kp.unwrap();
                            let p = bg.p.unwrap();
                            let psteps = vec![
                                lower_gate_strided(
                                    gdp_geom, sub_rows, gp.decay_pad_rows, gp.beta_pad_rows,
                                    s_dec, s_beta_in, gw.a_log, gw.dt_bias, s_slot_full, s_eg, s_beta,
                                ).unwrap(),
                                lower_preps(gdp_geom, sub_rows, side, s_qkv, gw.conv_w, s_slot_full, s_q, s_k, s_v, bg.conv).unwrap(),
                                lower_grid(
                                    gdp_geom, sub_rows, 1, bg.slots, s_q, s_k, s_v, s_eg, s_beta,
                                    s_cur.subspan(0, 4).unwrap(), s_val.subspan(0, 4).unwrap(),
                                    bg.state, kp, p, s_o,
                                ).unwrap(),
                                lower_post(gdp_geom, sub_rows, out_dim, 0, s_o, s_z, gw.o_norm, s_core).unwrap(),
                            ];
                            let ppreds = gdp_dag_predecessors(&psteps, &[]).unwrap();
                            let pnodes: Vec<Node> = psteps
                                .iter()
                                .enumerate()
                                .map(|(i, st)| Node {
                                    op: match st {
                                        GdpStep::Product(op) => op.clone(),
                                        GdpStep::Kernel(p, t, s) => {
                                            lower_pinned_node(p, t, s, backing, n3_code, &mut n3_slots)
                                        }
                                    },
                                    after: ppreds[i].clone(),
                                })
                                .collect();
                            check_compute_dag(pnodes, backing, &[bg.conv, bg.state, kp, p], &format!("{tag}/gdp_preps"));
                        }
                    }

                    let mut n3 = Vec::new();
                    let n_wo = emit_bf16_nk_rows(sub_rows, out_dim, d, [s_core, gw.wo, s_u], &[], &mut n3).unwrap();
                    emit_wres_write(
                        &launcher, d, s, sub_rows, max_forget, st_a, s_u,
                        gw.mixer_write_logit, gw.mixer_retention_logit, st_c, &n_wo, &mut n3,
                    )
                    .unwrap();
                    check_compute_dag(n3, backing, &[], &format!("{tag}/gdp_step3"));
                }

                // Sparse MQA: prep + HBM scan (8K, 32K, 1M) + 46 MiB SRAM streaming (1M, T>=64) + tiled attention!
                if cur_pos == 0 && matches!(sub_rows, 1 | 27 | 64 | 256 | 1024) {
                    if let Some(blk) = sparse_blk {
                        let MixerWeightsPlan::SparseMqa(sp) = &blk.mixer else { unreachable!() };
                        let sw = sp
                            .bind(backing.subspan(blk.mixer_slice.offset, sp.total_bytes).unwrap())
                            .unwrap();
                        let bs = bound_lane.sparse[0];
                        let idx_p = sp.indexer.as_ref().unwrap();
                        let idx_w = sw.indexer.unwrap();

                        let mut ssc = ScratchBump::new(block_work);
                        let s_h = ssc.take(d, sub_rows, 2).unwrap();
                        let _s_u = ssc.take(d, sub_rows, 2).unwrap();
                        let core_work = ssc.remaining_span().unwrap();

                        let mut csc = ScratchBump::new(core_work);
                        let s_cur = csc.alloc(4).unwrap();
                        let h_q = dsa_geom.q_heads;
                        let h_idx = dsa_geom.idx_heads;
                        let s_qin = csc.take(d, sub_rows, 2).unwrap();
                        let s_iq_raw = csc.take(h_idx * DSA_IDX_HEAD_DIM, sub_rows, 2).unwrap();
                        let s_ik_raw = csc.take(DSA_IDX_HEAD_DIM, sub_rows, 2).unwrap();
                        let s_iw_raw = csc.take(idx_p.weights_proj_pad_rows, sub_rows, 2).unwrap();
                        let q_el = if dsa_geom.is_fp8_indexer() { 1u64 } else { 2u64 };
                        let s_iq = csc.take(DSA_IDX_HEAD_DIM, h_idx * sub_rows, q_el).unwrap();
                        let s_weff = csc.take(64, sub_rows, 4).unwrap();

                        let mut prep_steps = vec![lower_layernorm(
                            dsa_geom, sub_rows, s_h, idx_w.q_input_norm_w, idx_w.q_input_norm_b, s_qin,
                        )
                        .unwrap()];
                        let mut mn = Vec::new();
                        emit_bf16_nk_rows(sub_rows, d, h_idx * DSA_IDX_HEAD_DIM, [s_qin, idx_w.wq_b, s_iq_raw], &[], &mut mn).unwrap();
                        emit_bf16_nk_rows(sub_rows, d, DSA_IDX_HEAD_DIM, [s_h, idx_w.wk, s_ik_raw], &[], &mut mn).unwrap();
                        emit_bf16_nk_rows(sub_rows, d, idx_p.weights_proj_pad_rows, [s_h, idx_w.weights_proj_pad, s_iw_raw], &[], &mut mn).unwrap();
                        for n in mn {
                            prep_steps.push(DsaStep::Product(n.op));
                        }
                        let idx_k = bs.cache.idx_k_cache.unwrap();
                        prep_steps.push(
                            lower_idx_prep(
                                dsa_geom, sub_rows, idx_p.weights_proj_pad_rows, bs.cache.max_len,
                                0, s_iq_raw, s_ik_raw, s_iw_raw, idx_w.k_norm_w, idx_w.k_norm_b,
                                s_cur, s_iq, s_weff, idx_k, bs.cache.idx_k_scale,
                            )
                            .unwrap(),
                        );
                        let prep_preds = dsa_dag_predecessors(&prep_steps, &[]).unwrap();
                        let mut preuse = vec![idx_k];
                        if let Some(iks) = bs.cache.idx_k_scale {
                            preuse.push(iks);
                        }
                        let pnodes: Vec<Node> = prep_steps
                            .iter()
                            .enumerate()
                            .map(|(i, st)| Node {
                                op: match st {
                                    DsaStep::Product(op) => op.clone(),
                                    DsaStep::Kernel(p, t, s) => {
                                        lower_pinned_node(p, t, s, backing, n3_code, &mut n3_slots)
                                    }
                                },
                                after: prep_preds[i].clone(),
                            })
                            .collect();
                        check_compute_dag(pnodes, backing, &preuse, &format!("{tag}/dsa_prep"));

                        for &active_keys in &[8_192u32, 32_768, 40_960, 65_536, 1_048_576] {
                            if prefer_sram_stream(dsa_geom, active_keys, sub_rows) {
                                let rt = sub_rows.min(DSA_STREAM_MAX_PANEL_ROWS);
                                let sram_plan = DsaSramStreamPlan::bind(sram_arena, dsa_geom, rt).unwrap();
                                let s_iq_sub = s_iq.subspan(0, u64::from(rt) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el).unwrap();
                                let s_weff_sub = s_weff.subspan(0, u64::from(rt) * 64 * 4).unwrap();
                                let s_opos_sub = s_out_pos.subspan(0, u64::from(rt) * u64::from(dsa_geom.topk) * 4).unwrap();
                                let ssteps = lower_indexer_sram_stream(
                                    dsa_geom, active_keys, 0, s_iq_sub, s_weff_sub,
                                    &bs.cache, s_cur, &sram_plan, s_opos_sub,
                                ).unwrap();
                                let spreds = dsa_dag_predecessors(&ssteps, &[]).unwrap();
                                let owned = [backing, sram_arena, n3_code];
                                let snodes: Vec<Node> = ssteps
                                    .iter()
                                    .enumerate()
                                    .map(|(i, st)| Node {
                                        op: match st {
                                            DsaStep::Product(op) => op.clone(),
                                            DsaStep::Kernel(p, t, s) => {
                                                lower_pinned_node_with_owned(p, t, s, &owned, n3_code, &mut n3_slots)
                                            }
                                        },
                                        after: spreds[i].clone(),
                                    })
                                    .collect();
                                let sreuse = sram_plan.reuse_spans(s_opos_sub);
                                check_compute_dag_with_buffers(
                                    snodes, &[backing, sram_arena], &sreuse,
                                    &format!("{tag}/dsa_sram_stream_{active_keys}"),
                                );
                            } else {
                                let raw_bf16 = dsa_geom.is_fp8_indexer();
                                let scan_chunk = hbm_scan_chunk_rows(active_keys, sub_rows, raw_bf16);
                                let mut scan_sc = csc;
                                let s_iq_sub = s_iq.subspan(0, u64::from(scan_chunk) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el).unwrap();
                                let s_weff_sub = s_weff.subspan(0, u64::from(scan_chunk) * 64 * 4).unwrap();
                                let s_opos_sub = s_out_pos.subspan(0, u64::from(scan_chunk) * u64::from(dsa_geom.topk) * 4).unwrap();
                                let mut sreuse = preuse.clone();
                                let idx_work = plan_hbm_indexer_scan(
                                    dsa_geom, active_keys, scan_chunk, raw_bf16, &mut scan_sc, &mut sreuse,
                                ).unwrap();
                                let ssteps = lower_indexer_scan(
                                    dsa_geom, scan_chunk, active_keys, 0, raw_bf16, s_iq_sub,
                                    s_weff_sub, &bs.cache, s_cur, &idx_work, s_opos_sub,
                                ).unwrap();
                                let spreds = dsa_dag_predecessors(&ssteps, &[]).unwrap();
                                let snodes: Vec<Node> = ssteps
                                    .iter()
                                    .enumerate()
                                    .map(|(i, st)| Node {
                                        op: match st {
                                            DsaStep::Product(op) => op.clone(),
                                            DsaStep::Kernel(p, t, s) => {
                                                lower_pinned_node(p, t, s, backing, n3_code, &mut n3_slots)
                                            }
                                        },
                                        after: spreds[i].clone(),
                                    })
                                    .collect();
                                check_compute_dag(snodes, backing, &sreuse, &format!("{tag}/dsa_scan_{active_keys}"));
                            }
                        }

                        // 32-row / 256-wave ping-pong tiled Sparse Attention!
                        let tile_q = sub_rows.min(DSA_ATTN_TILE_Q);
                        let wave_q = sub_rows.min(DSA_ATTN_WAVE_Q);
                        let mut asc = ScratchBump::new(core_work);
                        let _kcur = asc.alloc(4).unwrap();
                        let s_q = asc.take(h_q * DSA_HEAD_DIM, sub_rows, 2).unwrap();
                        let s_ki = asc.take(DSA_HEAD_DIM, sub_rows, 2).unwrap();
                        let s_vi = asc.take(DSA_HEAD_DIM, sub_rows, 2).unwrap();
                        let s_ao = asc.take(h_q * DSA_HEAD_DIM, sub_rows, 2).unwrap();
                        let need_t = DsaAttnTiledWork::bytes_needed(dsa_geom, tile_q, wave_q);
                        let s_tw = asc.alloc(need_t).unwrap();
                        let twork = DsaAttnTiledWork::bind(s_tw, dsa_geom, tile_q, wave_q).unwrap();
                        let waves = lower_sparse_attention_tiled(
                            dsa_geom, sub_rows, 0, s_q, s_ki, s_vi, &bs.cache, s_cur, s_out_pos,
                            &twork, s_ao,
                        ).unwrap();
                        for (wi, asteps) in waves.iter().enumerate() {
                            let apreds = dsa_dag_predecessors(asteps, &[]).unwrap();
                            let mut areuse = twork.reuse_spans();
                            if wi == 0 {
                                areuse.push(bs.cache.k_cache);
                                areuse.push(bs.cache.v_cache);
                                if let Some(kvs) = bs.cache.kv_scale {
                                    areuse.push(kvs);
                                }
                            }
                            let anodes: Vec<Node> = asteps
                                .iter()
                                .enumerate()
                                .map(|(i, st)| Node {
                                    op: match st {
                                        DsaStep::Product(op) => op.clone(),
                                        DsaStep::Kernel(p, t, s) => {
                                            lower_pinned_node(p, t, s, backing, n3_code, &mut n3_slots)
                                        }
                                    },
                                    after: apreds[i].clone(),
                                })
                                .collect();
                            check_compute_dag(anodes, backing, &areuse, &format!("{tag}/dsa_tiled_attn_w{wi}"));
                        }
                    }
                }

                // Dense FFN & chunked Shortcut MoE up to T=1,024!
                if cur_pos == 0 && matches!(sub_rows, 1 | 27 | 64 | 256 | 1024) {
                    if let Some(blk) = dense_blk {
                        let FfnWeightsPlan::Dense(dp) = &blk.ffn else { unreachable!() };
                        let d_cfg = DenseFfnConfig::from_block(&spec, &spec.blocks[blk.block_idx]).unwrap();
                        let dw = dp.bind(blk.ffn_slice.unwrap().bind(backing).unwrap()).unwrap();
                        let dsc = DenseFfnScratchLayout::plan(&d_cfg, sub_rows).unwrap();
                        let mut fsc = ScratchBump::new(block_work);
                        let s_fsc = fsc.alloc(dsc.total_bytes).unwrap();
                        let mut nodes = Vec::new();
                        emit_dense_ffn(&launcher, &d_cfg, &dw, st_c, st_b, s_fsc, sub_rows, &[], &mut nodes).unwrap();
                        check_compute_dag(nodes, backing, &[], &format!("{tag}/dense_ffn"));
                    }
                    if let Some(blk) = moe_blk {
                        let FfnWeightsPlan::ShortcutMoe(mp) = &blk.ffn else { unreachable!() };
                        let m_cfg = MoeBlockConfig::from_block(&spec, &spec.blocks[blk.block_idx]).unwrap();
                        let mw = mp.bind(blk.ffn_slice.unwrap().bind(backing).unwrap()).unwrap();
                        let t = sub_rows.min(MAX_MOE_CHUNK_ROWS);
                        let msc = MoeScratchLayout::plan(&m_cfg, t).unwrap();
                        let mut fsc = ScratchBump::new(block_work);
                        let s_fsc = fsc.alloc(msc.total_bytes).unwrap();
                        let len_b = u64::from(t) * row_stream_bytes;
                        let mut nodes = Vec::new();
                        emit_shortcut_moe(
                            &launcher, &m_cfg, &mw,
                            st_a.subspan(0, len_b).unwrap(),
                            st_c.subspan(0, len_b).unwrap(),
                            st_b.subspan(0, len_b).unwrap(),
                            s_fsc, t, &[], &[], &mut nodes,
                        ).unwrap();
                        check_compute_dag(nodes, backing, &[], &format!("{tag}/shortcut_moe"));
                    }
                }

                // Chunked Final head & MTP on last stage.
                if rank + 1 == n_cards && cur_pos == 0 && matches!(sub_rows, 1 | 27 | 64 | 1024) {
                    let (hsl, hp) = arena.head.as_ref().unwrap();
                    let hw = hp.bind(hsl.bind(backing).unwrap()).unwrap();
                    let elem_bytes = if hp.unemb_logits_in_fp32 { 4u64 } else { 2u64 };
                    let ht = sub_rows.min(HEAD_ALL_LOGITS_CHUNK);
                    let mut hsc = ScratchBump::new(block_work);
                    let s_hf = hsc.take(hp.dim, ht, 2).unwrap();
                    let s_lg = hsc.take(hp.vocab_size, ht, elem_bytes).unwrap();
                    let hchunks = emit_final_head_chunks(
                        &launcher, hp, &hw, norm_eps,
                        st_a.subspan(0, u64::from(ht) * row_stream_bytes).unwrap(),
                        s_hf, s_lg, ht,
                    )
                    .unwrap();
                    for (ci, chunk_nodes) in hchunks.into_iter().enumerate() {
                        check_compute_dag(chunk_nodes, backing, &[], &format!("{tag}/head_{ci}"));
                    }

                    let mt = sub_rows.min(MTP_MAX_SUB_ROWS);
                    let (msl, mp) = arena.mtp.as_ref().unwrap();
                    let mw = mp.bind(msl.bind(backing).unwrap()).unwrap();
                    let mut msc = ScratchBump::new(scratch_base);
                    let _s_toks = msc.alloc(u64::from(mt) * 4).unwrap();
                    let _s_emb = msc.take(d, mt, 2).unwrap();
                    let _s_hin = msc.take(d, mt, 2).unwrap();
                    let s_en = msc.take(d, mt, 2).unwrap();
                    let s_hn = msc.take(d, mt, 2).unwrap();
                    let s_cat = msc.take(2 * d, mt, 2).unwrap();
                    let s_r0 = msc.take(d, mt, 2).unwrap();
                    let _s_ha = msc.take(d, mt, 2).unwrap();
                    let _s_ao = msc.take(d, mt, 2).unwrap();
                    let s_r1 = msc.take(d, mt, 2).unwrap();
                    let s_r2 = msc.take(d, mt, 2).unwrap();
                    let _s_oh = msc.take(d, mt, 2).unwrap();
                    let _s_op = msc.take(mtp_geom.topk, mt, 4).unwrap();
                    let mwork = msc.remaining_span().unwrap();

                    let row_bytes = u64::from(d) * 2;
                    let row_u32 = row_bytes as u32;
                    let e1 = EdmaTransfer::pitched(s_en, s_cat, mt, row_u32, [row_u32, 2 * row_u32], Element::Bf16).unwrap();
                    check_edma_dag(&[Node { op: Operation::Edma(e1), after: vec![] }], backing, &format!("{tag}/mtp_cat_e"));
                    let dst_h = s_cat.subspan(row_bytes, s_cat.bytes() - row_bytes).unwrap();
                    let e2 = EdmaTransfer::pitched(s_hn, dst_h, mt, row_u32, [row_u32, 2 * row_u32], Element::Bf16).unwrap();
                    check_edma_dag(&[Node { op: Operation::Edma(e2), after: vec![] }], backing, &format!("{tag}/mtp_cat_h"));

                    let mut ln = Vec::new();
                    emit_bf16_nk_rows(mt, 2 * d, d, [s_cat, mw.linear, s_r0], &[], &mut ln).unwrap();
                    check_compute_dag(ln, backing, &[], &format!("{tag}/mtp_linear"));

                    let mcfg = MtpMoeConfig::from_spec(&spec, 0).unwrap();
                    let msl_sc = MtpMoeScratchLayout::plan(&mcfg, mt).unwrap();
                    let mut mmsc = ScratchBump::new(mwork);
                    let s_mm = mmsc.alloc(msl_sc.total_bytes).unwrap();
                    let mut mn = Vec::new();
                    emit_mtp_moe(&launcher, &mcfg, &mw.layers[0].moe, s_r0, s_r1, s_r2, s_mm, mt, &[], &[], &mut mn).unwrap();
                    check_compute_dag(mn, backing, &[], &format!("{tag}/mtp_moe"));
                }
            }
        }
    }
}

/// Binds every Sparse MQA indexer & attention program through `DirectStageBackend`'s exact
/// dispatch (`prefer_sram_stream` vs `plan_hbm_indexer_scan` single/two-stage +
/// `lower_sparse_attention_tiled`) across EVERY context class from 2K to 1M on BOTH sides of
/// every border (`4K`, `8K`, `32K`, `64K`, `128K`, `256K`, `1M`) for `rows = 1, 4, 32, 64, 1024`,
/// covering both BF16 KV (default) and FP8 KV for Nano and Flash.
#[test]
fn indexer_and_attention_bind_every_context_border_2k_to_1m_for_1_4_32_1024() {
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, 64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_full =
        Arena::sram(g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES)
            .unwrap();
    let sram_arena = sram_full
        .backing()
        .subspan(0, DSA_SRAM_ARENA_BYTES)
        .unwrap();
    let mut n3_slots: BTreeMap<&'static str, usize> = BTreeMap::new();

    const CONTEXT_BORDERS: &[u32] = &[
        2_048,
        3_968,
        4_096,
        4_224,
        8_064,
        8_192,
        8_320,
        32_640,
        32_768,
        32_896,
        40_960,
        65_408,
        65_536,
        65_664,
        130_944,
        131_072,
        131_200,
        262_144,
        1_048_448,
        1_048_576,
    ];
    const ROW_WIDTHS: &[u32] = &[1, 4, 32, 64, 1_024];

    let mut hit_hbm_single_multi_chunk_1row = false;
    let mut hit_hbm_two_stage_32k_to_64k = false;
    let mut hit_sram_stream = false;

    for (label, spec, n_cards, kv_fmt) in [
        ("Nano-BF16KV", nano_spec_for_tests(), 1usize, KvCacheFormat::Bf16),
        ("Nano-FP8KV", nano_spec_for_tests(), 1usize, KvCacheFormat::Fp8Group128F32Scale),
        ("Flash-BF16KV", flash_spec_for_tests(), 4usize, KvCacheFormat::Bf16),
        ("Flash-FP8KV", flash_spec_for_tests(), 4usize, KvCacheFormat::Fp8Group128F32Scale),
    ] {
        let max_ctx = 1_048_576u64;
        let budgets: Vec<CardBudget> = (0..n_cards)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let mut state_opts = spec.default_state_opts(max_ctx, 1);
        state_opts.kv_format = kv_fmt;
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 16,
                tile_rows: STAGE_MAX_WIDE_SUB_ROWS,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            budgets,
        )
        .unwrap_or_else(|e| panic!("{label} 1M placement request: {e}"));
        let placement = plan_placement(&req).unwrap_or_else(|e| panic!("{label} 1M placement: {e}"));
        let arena = StageArenaPlan::plan(
            &spec,
            &placement,
            &placement.stages[0],
            state_opts,
            STAGE_MAX_WIDE_SUB_ROWS,
            2,
            16,
        )
        .unwrap_or_else(|e| panic!("{label} stage 0 arena: {e}"));
        let backing = Arena::hbm(0x1001_6008_0000_0000, arena.total_hbm_bytes)
            .unwrap()
            .backing();
        let state_span = arena.state_arena.bind(backing).unwrap();
        let lspan = arena.lane_state.lane_span(state_span, 0).unwrap();
        let bound_lane = arena.lane_state.bind_lane(lspan).unwrap();
        let scratch_base = arena.scratch.bind(backing).unwrap();

        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();
        let bs = bound_lane.sparse[0];
        let idx_k = bs.cache.idx_k_cache.unwrap();
        let d = dsa_geom.dim;
        let s = spec.wide_residual.num_residuals as u32;
        let h_q = dsa_geom.q_heads;
        let h_idx = dsa_geom.idx_heads;
        let q_el = if dsa_geom.is_fp8_indexer() { 1u64 } else { 2u64 };

        for &sub_rows in ROW_WIDTHS {
            let mut sc = ScratchBump::new(scratch_base);
            let _s_toks = sc.alloc(u64::from(sub_rows) * 4).unwrap();
            let _s_emb_tmp = sc.take(d, sub_rows, 2).unwrap();
            let _st_a = sc.take(d * s, sub_rows, 2).unwrap();
            let _st_b = sc.take(d * s, sub_rows, 2).unwrap();
            let _st_c = sc.take(d * s, sub_rows, 2).unwrap();
            let s_out_pos = sc.take(dsa_geom.topk, sub_rows, 4).unwrap();
            let block_work = sc.remaining_span().unwrap();

            let mut ssc = ScratchBump::new(block_work);
            let _s_h = ssc.take(d, sub_rows, 2).unwrap();
            let _s_u = ssc.take(d, sub_rows, 2).unwrap();
            let core_work = ssc.remaining_span().unwrap();

            let mut csc = ScratchBump::new(core_work);
            let s_cur = csc.alloc(4).unwrap();
            let _s_qin = csc.take(d, sub_rows, 2).unwrap();
            let _s_iq_raw = csc.take(h_idx * DSA_IDX_HEAD_DIM, sub_rows, 2).unwrap();
            let _s_ik_raw = csc.take(DSA_IDX_HEAD_DIM, sub_rows, 2).unwrap();
            let _s_iw_raw = csc.take(64, sub_rows, 2).unwrap();
            let s_iq = csc.take(DSA_IDX_HEAD_DIM, h_idx * sub_rows, q_el).unwrap();
            let s_weff = csc.take(64, sub_rows, 4).unwrap();

            for &total_pos in CONTEXT_BORDERS {
                let active_keys = total_pos.next_multiple_of(128).min(bs.cache.max_len);
                let stream_active_keys =
                    total_pos.next_multiple_of(DSA_STREAM_TILE_K).min(bs.cache.max_len);
                let tag = format!("{label}/T={sub_rows}/pos={total_pos}/ak={active_keys}");

                if prefer_sram_stream(dsa_geom, stream_active_keys, sub_rows) {
                    hit_sram_stream = true;
                    let rt = sub_rows.min(DSA_STREAM_MAX_PANEL_ROWS);
                    let sram_plan = DsaSramStreamPlan::bind(sram_arena, dsa_geom, rt).unwrap();
                    let s_iq_sub = s_iq
                        .subspan(0, u64::from(rt) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el)
                        .unwrap();
                    let s_weff_sub = s_weff.subspan(0, u64::from(rt) * 64 * 4).unwrap();
                    let s_opos_sub = s_out_pos
                        .subspan(0, u64::from(rt) * u64::from(dsa_geom.topk) * 4)
                        .unwrap();
                    let ssteps = lower_indexer_sram_stream(
                        dsa_geom,
                        stream_active_keys,
                        0,
                        s_iq_sub,
                        s_weff_sub,
                        &bs.cache,
                        s_cur,
                        &sram_plan,
                        s_opos_sub,
                    )
                    .unwrap();
                    let spreds = dsa_dag_predecessors(&ssteps, &[]).unwrap();
                    let owned = [backing, sram_arena, n3_code];
                    let snodes: Vec<Node> = ssteps
                        .iter()
                        .enumerate()
                        .map(|(i, st)| Node {
                            op: match st {
                                DsaStep::Product(op) => op.clone(),
                                DsaStep::Kernel(p, t, s) => lower_pinned_node_with_owned(
                                    p, t, s, &owned, n3_code, &mut n3_slots,
                                ),
                            },
                            after: spreds[i].clone(),
                        })
                        .collect();
                    let sreuse = sram_plan.reuse_spans(s_opos_sub);
                    check_compute_dag_with_buffers(
                        snodes,
                        &[backing, sram_arena],
                        &sreuse,
                        &format!("{tag}/sram_stream"),
                    );
                } else {
                    let raw_bf16 = dsa_geom.is_fp8_indexer();
                    let rt = hbm_scan_chunk_rows(active_keys, sub_rows, raw_bf16);
                    let full_chunks = sub_rows / rt;
                    let fuse_full_chunks = full_chunks > 1
                        && raw_bf16
                        && active_keys <= DSA_STAGE1_CHUNK
                        && active_keys >= 512
                        && active_keys.is_multiple_of(512)
                        && crate::engine::direct_dense::panel(h_idx * rt);
                    if active_keys > DSA_STAGE1_CHUNK && active_keys <= DSA_SINGLE_STAGE_MAX {
                        if rt == 1 {
                            hit_hbm_single_multi_chunk_1row = true;
                        } else {
                            hit_hbm_two_stage_32k_to_64k = true;
                        }
                    }
                    if fuse_full_chunks {
                        let mut scan_sc = csc;
                        let s_raw0 = scan_sc.take(active_keys, h_idx * rt, 2).unwrap();
                        let s_raw1 = scan_sc.take(active_keys, h_idx * rt, 2).unwrap();
                        let s_uk = scan_sc.take(active_keys, rt, 4).unwrap();
                        let s_bm = scan_sc.take(64, bitmap_groups(active_keys) * rt, 4).unwrap();
                        let mut ssteps = Vec::with_capacity(full_chunks as usize * 4);
                        for ci in 0..full_chunks {
                            let r0 = ci * rt;
                            let s_iq_sub = s_iq
                                .subspan(
                                    u64::from(r0) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                                    u64::from(rt) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                                )
                                .unwrap();
                            let s_weff_sub = s_weff
                                .subspan(u64::from(r0) * 64 * 4, u64::from(rt) * 64 * 4)
                                .unwrap();
                            let s_opos_sub = s_out_pos
                                .subspan(
                                    u64::from(r0) * u64::from(dsa_geom.topk) * 4,
                                    u64::from(rt) * u64::from(dsa_geom.topk) * 4,
                                )
                                .unwrap();
                            let idx_work = DsaIndexerWork {
                                chunks_batch: 1,
                                raw: if ci & 1 == 0 { s_raw0 } else { s_raw1 },
                                raw_alt: None,
                                ukey: s_uk,
                                bm1: s_bm,
                                cand_ukey: None,
                                cand_pos: None,
                                bm2: None,
                            };
                            ssteps.extend(
                                lower_indexer_scan(
                                    dsa_geom,
                                    rt,
                                    active_keys,
                                    r0,
                                    raw_bf16,
                                    s_iq_sub,
                                    s_weff_sub,
                                    &bs.cache,
                                    s_cur,
                                    &idx_work,
                                    s_opos_sub,
                                )
                                .unwrap(),
                            );
                        }
                        let mut sreuse = vec![s_raw0, s_raw1, s_uk, s_bm, idx_k];
                        if let Some(iks) = bs.cache.idx_k_scale {
                            sreuse.push(iks);
                        }
                        let spreds = dsa_dag_predecessors(&ssteps, &[]).unwrap();
                        let snodes: Vec<Node> = ssteps
                            .iter()
                            .enumerate()
                            .map(|(i, st)| Node {
                                op: match st {
                                    DsaStep::Product(op) => op.clone(),
                                    DsaStep::Kernel(p, t, s) => {
                                        lower_pinned_node(p, t, s, backing, n3_code, &mut n3_slots)
                                    }
                                },
                                after: spreds[i].clone(),
                            })
                            .collect();
                        check_compute_dag(
                            snodes,
                            backing,
                            &sreuse,
                            &format!("{tag}/hbm_scan_fused"),
                        );
                    } else {
                        let mut scan_sc = csc;
                        let s_iq_sub = s_iq
                            .subspan(0, u64::from(rt) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el)
                            .unwrap();
                        let s_weff_sub = s_weff.subspan(0, u64::from(rt) * 64 * 4).unwrap();
                        let s_opos_sub = s_out_pos
                            .subspan(0, u64::from(rt) * u64::from(dsa_geom.topk) * 4)
                            .unwrap();
                        let mut sreuse = vec![idx_k];
                        if let Some(iks) = bs.cache.idx_k_scale {
                            sreuse.push(iks);
                        }
                        let idx_work = plan_hbm_indexer_scan(
                            dsa_geom,
                            active_keys,
                            rt,
                            raw_bf16,
                            &mut scan_sc,
                            &mut sreuse,
                        )
                        .unwrap();
                        let ssteps = lower_indexer_scan(
                            dsa_geom,
                            rt,
                            active_keys,
                            0,
                            raw_bf16,
                            s_iq_sub,
                            s_weff_sub,
                            &bs.cache,
                            s_cur,
                            &idx_work,
                            s_opos_sub,
                        )
                        .unwrap();
                        let spreds = dsa_dag_predecessors(&ssteps, &[]).unwrap();
                        let snodes: Vec<Node> = ssteps
                            .iter()
                            .enumerate()
                            .map(|(i, st)| Node {
                                op: match st {
                                    DsaStep::Product(op) => op.clone(),
                                    DsaStep::Kernel(p, t, s) => {
                                        lower_pinned_node(p, t, s, backing, n3_code, &mut n3_slots)
                                    }
                                },
                                after: spreds[i].clone(),
                            })
                            .collect();
                        check_compute_dag(snodes, backing, &sreuse, &format!("{tag}/hbm_scan"));
                    }
                }
            }

            // Also verify tiled sparse attention binds for this (label, sub_rows) at 1M cache.
            let tile_q = sub_rows.min(DSA_ATTN_TILE_Q);
            let wave_q = sub_rows.min(DSA_ATTN_WAVE_Q);
            let mut asc = ScratchBump::new(core_work);
            let _kcur = asc.alloc(4).unwrap();
            let s_q = asc.take(h_q * DSA_HEAD_DIM, sub_rows, 2).unwrap();
            let s_ki = asc.take(DSA_HEAD_DIM, sub_rows, 2).unwrap();
            let s_vi = asc.take(DSA_HEAD_DIM, sub_rows, 2).unwrap();
            let s_ao = asc.take(h_q * DSA_HEAD_DIM, sub_rows, 2).unwrap();
            let need_t = DsaAttnTiledWork::bytes_needed(dsa_geom, tile_q, wave_q);
            let s_tw = asc.alloc(need_t).unwrap();
            let twork = DsaAttnTiledWork::bind(s_tw, dsa_geom, tile_q, wave_q).unwrap();
            let waves = lower_sparse_attention_tiled(
                dsa_geom,
                sub_rows,
                0,
                s_q,
                s_ki,
                s_vi,
                &bs.cache,
                s_cur,
                s_out_pos,
                &twork,
                s_ao,
            )
            .unwrap();
            for (wi, asteps) in waves.iter().enumerate() {
                let apreds = dsa_dag_predecessors(asteps, &[]).unwrap();
                let mut areuse = twork.reuse_spans();
                if wi == 0 {
                    areuse.push(bs.cache.k_cache);
                    areuse.push(bs.cache.v_cache);
                    if let Some(kvs) = bs.cache.kv_scale {
                        areuse.push(kvs);
                    }
                }
                let anodes: Vec<Node> = asteps
                    .iter()
                    .enumerate()
                    .map(|(i, st)| Node {
                        op: match st {
                            DsaStep::Product(op) => op.clone(),
                            DsaStep::Kernel(p, t, s) => {
                                lower_pinned_node(p, t, s, backing, n3_code, &mut n3_slots)
                            }
                        },
                        after: apreds[i].clone(),
                    })
                    .collect();
                check_compute_dag(
                    anodes,
                    backing,
                    &areuse,
                    &format!("{label}/T={sub_rows}/tiled_attn_w{wi}"),
                );
            }
        }
    }
    assert!(hit_hbm_single_multi_chunk_1row, "must cover 32K..64K rows=1 path");
    assert!(hit_hbm_two_stage_32k_to_64k, "must cover 32K..64K rows>1 two-stage path");
    assert!(hit_sram_stream, "must cover >32K rows>=64 SRAM streaming path");
}

/// Measures the exact `Dag::tiled_window_pages` footprint of Flash-422B's 1M (`1,048,576`)
/// unaligned partial tail (`pos = 1,045,504, rows = 991`, 4 SRAM-stream panels `[256, 256, 256, 223]`,
/// 1,024 nodes/panel — the exact failure point of both BF16 and FP8 V2 in the 4-HPU context
/// benchmark) as well as full `1,048,576` boundary tails (`rows = 1,023` & `rows = 1,024`),
/// verifying every panel fits inside Gaudi 2's 128 MiB (`32,768`-page) `hbm_shared` pool once
/// defragmented and recovers cleanly via [`try_single_or_flush`] from a 4,821-page fragmented pool.
#[test]
fn flash_1m_partial_tail_991_indexer_dag_fits_shared_pool_and_recovers_from_fragmentation() {
    use g2cf_exec::packets::PacketError;

    let spec = flash_spec_for_tests();
    let max_ctx = 1_048_576u64;
    let budgets: Vec<CardBudget> = (0..4usize)
        .map(|r| {
            let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x10 + r)).unwrap();
            CardBudget::from_dram_bytes(pci, 96 << 30, false)
        })
        .collect();
    let n3_code = Arena::hbm(0x1001_60fa_0000_0000, 64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let sram_full =
        Arena::sram(g2cf_exec::arena::SRAM_BYTES - g2cf_exec::arena::SCAL_BARRIER_BYTES).unwrap();
    let sram_arena = sram_full.backing().subspan(0, DSA_SRAM_ARENA_BYTES).unwrap();
    let mut n3_slots: BTreeMap<&'static str, usize> = BTreeMap::new();

    for (label, kv_fmt) in [
        ("Flash-BF16KV", KvCacheFormat::Bf16),
        ("Flash-FP8KV", KvCacheFormat::Fp8Group128F32Scale),
    ] {
        let mut state_opts = spec.default_state_opts(max_ctx, 1);
        state_opts.kv_format = kv_fmt;
        let req = PlacementRequest::from_spec(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: 16,
                tile_rows: STAGE_MAX_WIDE_SUB_ROWS,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            budgets.clone(),
        )
        .unwrap();
        let placement = plan_placement(&req).unwrap();
        let arena = StageArenaPlan::plan(
            &spec,
            &placement,
            &placement.stages[0],
            state_opts,
            STAGE_MAX_WIDE_SUB_ROWS,
            2,
            16,
        )
        .unwrap();
        let backing = Arena::hbm(0x1001_6008_0000_0000, arena.total_hbm_bytes)
            .unwrap()
            .backing();
        let state_span = arena.state_arena.bind(backing).unwrap();
        let lspan = arena.lane_state.lane_span(state_span, 0).unwrap();
        let bound_lane = arena.lane_state.bind_lane(lspan).unwrap();
        let scratch_base = arena.scratch.bind(backing).unwrap();
        let dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            state_opts.kv_format,
            state_opts.indexer_format,
        )
        .unwrap();
        let bs = bound_lane.sparse[0];
        let d = dsa_geom.dim;
        let s = spec.wide_residual.num_residuals as u32;
        let h_idx = dsa_geom.idx_heads;
        let q_el = if dsa_geom.is_fp8_indexer() { 1u64 } else { 2u64 };

        // Exact failing 1M tail (1,045,504 + 991 = 1,046,495) plus full 1,048,576 boundary.
        for &(cur_pos, sub_rows) in &[
            (1_045_504u64, 991u32),
            (1_047_553u64, 1_023u32),
            (1_047_552u64, 1_024u32),
        ] {
            let stream_active_keys = ((cur_pos + u64::from(sub_rows)) as u32)
                .next_multiple_of(DSA_STREAM_TILE_K)
                .min(bs.cache.max_len);
            assert_eq!(stream_active_keys, 1_048_576, "{label}: expected full 1M active keys");
            assert!(prefer_sram_stream(dsa_geom, stream_active_keys, sub_rows));

            let mut sc = ScratchBump::new(scratch_base);
            let _s_toks = sc.alloc(u64::from(sub_rows) * 4).unwrap();
            let _s_emb = sc.take(d, sub_rows, 2).unwrap();
            let _st_a = sc.take(d * s, sub_rows, 2).unwrap();
            let _st_b = sc.take(d * s, sub_rows, 2).unwrap();
            let _st_c = sc.take(d * s, sub_rows, 2).unwrap();
            let s_out_pos = sc.take(dsa_geom.topk, sub_rows, 4).unwrap();
            let mut ssc = ScratchBump::new(sc.remaining_span().unwrap());
            let _s_h = ssc.take(d, sub_rows, 2).unwrap();
            let _s_u = ssc.take(d, sub_rows, 2).unwrap();
            let mut csc = ScratchBump::new(ssc.remaining_span().unwrap());
            let s_cur = csc.alloc(4).unwrap();
            let _s_qin = csc.take(d, sub_rows, 2).unwrap();
            let _s_iq_raw = csc.take(h_idx * DSA_IDX_HEAD_DIM, sub_rows, 2).unwrap();
            let _s_ik_raw = csc.take(DSA_IDX_HEAD_DIM, sub_rows, 2).unwrap();
            let _s_iw_raw = csc.take(64, sub_rows, 2).unwrap();
            let s_iq = csc.take(DSA_IDX_HEAD_DIM, h_idx * sub_rows, q_el).unwrap();
            let s_weff = csc.take(64, sub_rows, 4).unwrap();

            let mut max_panel_pages = 0usize;
            let mut r0 = 0u32;
            while r0 < sub_rows {
                let rt = (sub_rows - r0).min(DSA_STREAM_MAX_PANEL_ROWS);
                let sram_plan = DsaSramStreamPlan::bind(sram_arena, dsa_geom, rt).unwrap();
                let s_iq_sub = s_iq
                    .subspan(
                        u64::from(r0) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                        u64::from(rt) * u64::from(h_idx * DSA_IDX_HEAD_DIM) * q_el,
                    )
                    .unwrap();
                let s_weff_sub = s_weff
                    .subspan(u64::from(r0) * 64 * 4, u64::from(rt) * 64 * 4)
                    .unwrap();
                let s_opos_sub = s_out_pos
                    .subspan(
                        u64::from(r0) * u64::from(dsa_geom.topk) * 4,
                        u64::from(rt) * u64::from(dsa_geom.topk) * 4,
                    )
                    .unwrap();
                let ssteps = lower_indexer_sram_stream(
                    dsa_geom,
                    stream_active_keys,
                    r0,
                    s_iq_sub,
                    s_weff_sub,
                    &bs.cache,
                    s_cur,
                    &sram_plan,
                    s_opos_sub,
                )
                .unwrap();
                assert_eq!(ssteps.len(), 256 * 4, "1M stream must emit 256 x 4 = 1,024 steps");
                let spreds = dsa_dag_predecessors(&ssteps, &[]).unwrap();
                let owned = [backing, sram_arena, n3_code];
                let snodes: Vec<Node> = ssteps
                    .iter()
                    .enumerate()
                    .map(|(i, st)| Node {
                        op: match st {
                            DsaStep::Product(op) => op.clone(),
                            DsaStep::Kernel(p, t, s) => lower_pinned_node_with_owned(
                                p, t, s, &owned, n3_code, &mut n3_slots,
                            ),
                        },
                        after: spreds[i].clone(),
                    })
                    .collect();
                let sreuse = sram_plan.reuse_spans(s_opos_sub);
                let wired = Dag::with_tiled_reuse(snodes, &[backing, sram_arena], &sreuse).unwrap();
                let pages = Dag::tiled_window_pages(&wired, &sreuse, STOCK_COMPLETION_DEPTH)
                    .unwrap();
                assert!(
                    pages > 0 && pages < 31_000,
                    "{label} pos={cur_pos} T={sub_rows} rt={rt}: 1M panel needs {pages} pages (pool ~31,549)"
                );
                max_panel_pages = max_panel_pages.max(pages);
                r0 += rt;
            }

            // Simulate the exact 4-HPU fragmented `hbm_shared` state (4,821 free pages fragmented
            // into holes smaller than `max_panel_pages`, ~31,549 total command pages): without full
            // flush, incremental eviction to ~5,088 fragmented pages still refuses; `try_single_or_flush`
            // flushes unpinned entries to coalesce the pool and succeeds cleanly!
            struct FragPool {
                guard: SramFlightGuard,
                holes: Vec<usize>,
                cached_pages: usize,
            }
            let hole = (max_panel_pages / 2).max(1);
            let n_holes = 4_821usize.div_ceil(hole);
            let mut frag = FragPool {
                guard: SramFlightGuard::new(),
                holes: vec![hole; n_holes],
                cached_pages: 31_549usize.saturating_sub(hole * n_holes),
            };
            let acquired = try_single_or_flush(
                &mut frag,
                |s| &s.guard,
                |s| s.holes.iter().sum(),
                |s| {
                    let Some(h) = s.holes.iter_mut().find(|h| **h >= max_panel_pages) else {
                        return Err(Admission::Single.refused(
                            true,
                            Box::new(PacketError::CommandSpace),
                            "prepare_tiled_windows_reusing DAG",
                        ));
                    };
                    *h -= max_panel_pages;
                    Ok(max_panel_pages)
                },
                |s, mode| match mode {
                    ReclaimMode::Incremental(_) => {
                        let evict = hole.min(s.cached_pages);
                        s.cached_pages -= evict;
                        s.holes.push(evict);
                        Ok(evict > 0)
                    }
                    ReclaimMode::Full => {
                        if s.cached_pages == 0 {
                            return Ok(false);
                        }
                        let total = s.holes.iter().sum::<usize>() + s.cached_pages;
                        s.cached_pages = 0;
                        s.holes = vec![total];
                        Ok(true)
                    }
                    _ => Ok(false),
                },
            );
            assert_eq!(
                acquired,
                Ok(Some(max_panel_pages)),
                "{label} pos={cur_pos} T={sub_rows}: 1M panel ({max_panel_pages} pages) must recover from fragmented pool"
            );
        }
    }
}

#[test]
fn ref_check_fails_when_meta_missing_generated_tokens() {
    let dir = std::env::temp_dir().join(format!("nc-ref-meta-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Missing generated_tokens -> MUST fail (never return empty vec).
    std::fs::write(dir.join("meta.json"), r#"{"prompt_tokens": [1, 2, 3]}"#).unwrap();
    let err = read_meta_prompt_tokens(&dir).unwrap_err();
    assert!(err.contains("generated_tokens"), "unexpected err: {err}");

    // Empty generated_tokens -> MUST fail.
    std::fs::write(
        dir.join("meta.json"),
        r#"{"prompt_tokens": [1, 2, 3], "generated_tokens": []}"#,
    )
    .unwrap();
    assert!(read_meta_prompt_tokens(&dir).is_err());

    // Real N1 meta.json schema ("generated_tokens") -> succeeds with exact IDs.
    std::fs::write(
        dir.join("meta.json"),
        r#"{"prompt_tokens": [1, 2, 3], "generated_tokens": [13125, 1046, 3339]}"#,
    )
    .unwrap();
    let (p, g) = read_meta_prompt_tokens(&dir).unwrap();
    assert_eq!(p, vec![1, 2, 3]);
    assert_eq!(g, vec![13125, 1046, 3339]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn format_cache_close_line_matches_contract_and_single_write() {
    struct CountingWriter {
        writes: usize,
        buf: Vec<u8>,
    }
    impl Write for CountingWriter {
        fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
            self.writes += 1;
            self.buf.extend_from_slice(data);
            Ok(data.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let w = ProgramCacheStats { hits: 300, misses: 160, evictions: 135, entries: 12 };
    let p = ProgramCacheStats { hits: 154, misses: 2, evictions: 0, entries: 2 };
    let d = ProgramCacheStats { hits: 5424, misses: 15, evictions: 0, entries: 15 };
    let m = ProgramCacheStats { hits: 1596, misses: 9, evictions: 0, entries: 4 };
    let line = format_cache_close_line(2, w, p, d, m);

    assert_eq!(
        line,
        "[PROFILE cache_close stage 2] wide=300/160/135 prefill=154/2/0 decode=5424/15/0 mtp=1596/9/0 (hits/misses/evictions)\n"
    );
    assert!(line.len() < 4096, "line must stay well under PIPE_BUF: {}", line.len());
    assert!(!line[..line.len() - 1].contains('\n'));

    let mut single = CountingWriter { writes: 0, buf: Vec::new() };
    write_single_line(&mut single, &line);
    assert_eq!(single.writes, 1, "write_single_line must issue exactly one write call");
    assert_eq!(single.buf, line.as_bytes());

    // Contrast: formatted writeln! issues many write() fragments, which interleave across
    // concurrent worker processes sharing an unbuffered stderr fd.
    let mut multi = CountingWriter { writes: 0, buf: Vec::new() };
    writeln!(
        multi,
        "[PROFILE cache_close stage {}] wide={}/{}/{} prefill={}/{}/{} decode={}/{}/{} mtp={}/{}/{} (hits/misses/evictions)",
        2, w.hits, w.misses, w.evictions, p.hits, p.misses, p.evictions,
        d.hits, d.misses, d.evictions, m.hits, m.misses, m.evictions,
    )
    .unwrap();
    assert!(multi.writes > 1, "expected writeln! to split format fragments");
    assert_eq!(multi.buf, single.buf);
}

#[test]
fn concurrent_stage_profile_writes_never_interleave_on_shared_file_and_pipe() {
    const STAGES: usize = 4;
    const ROUNDS: usize = 400;

    let expected_close: Vec<String> = (0..STAGES)
        .map(|rank| {
            format_cache_close_line(
                rank,
                ProgramCacheStats { hits: 240 + rank as u64 * 10, misses: 128 + rank as u64, evictions: 93 + rank as u64 * 11, entries: 8 },
                ProgramCacheStats { hits: 115 + rank as u64 * 13, misses: 2, evictions: 0, entries: 2 },
                ProgramCacheStats { hits: 5568, misses: 15, evictions: 0, entries: 15 },
                ProgramCacheStats { hits: if rank == 3 { 1641 } else { 0 }, misses: if rank == 3 { 8 } else { 0 }, evictions: 0, entries: 0 },
            )
        })
        .collect();
    let expected_evict: Vec<String> = (0..STAGES)
        .map(|rank| {
            format!(
                "[PROFILE evict stage {rank} reason=wide] freed=1 free_pages={} wide=8 prefill=2 decode=15 mtp=0\n",
                3100 + rank * 17
            )
        })
        .collect();

    let assert_log_clean = |raw: &str, rounds: usize, label: &str| {
        assert!(raw.ends_with('\n'), "{label}: log ended mid-line");
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), STAGES * rounds * 2, "{label}: unexpected line count");
        let mut close_counts = [0usize; STAGES];
        let mut evict_counts = [0usize; STAGES];
        for (idx, line) in lines.iter().enumerate() {
            assert!(
                line.starts_with("[PROFILE ") && line.matches("PROFILE").count() == 1,
                "{label}: mixed PROFILE line at {idx}: {line:?}"
            );
            if line.contains("cache_close") || line.contains("(hits/misses/evictions)") {
                let matched = (0..STAGES).find(|&r| *line == expected_close[r].trim_end_matches('\n'));
                let r = matched.unwrap_or_else(|| {
                    panic!("{label}: corrupted cache_close line at {idx}: {line:?}")
                });
                close_counts[r] += 1;
            } else {
                let matched = (0..STAGES).find(|&r| *line == expected_evict[r].trim_end_matches('\n'));
                let r = matched.unwrap_or_else(|| {
                    panic!("{label}: corrupted evict line at {idx}: {line:?}")
                });
                evict_counts[r] += 1;
            }
        }
        assert_eq!(close_counts, [rounds; STAGES], "{label}: wrong per-stage close counts");
        assert_eq!(evict_counts, [rounds; STAGES], "{label}: wrong per-stage evict counts");
    };

    // 1. Shared open file description (non-O_APPEND, identical to forked card workers inheriting
    //    `>"$srv_log" 2>&1`).
    let path = std::env::temp_dir().join(format!(
        "nc-cache-close-concurrent-{}-{}.log",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos()
    ));
    let base_file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(STAGES));
    std::thread::scope(|sc| {
        for rank in 0..STAGES {
            let mut f = base_file.try_clone().unwrap();
            let b = Arc::clone(&barrier);
            let c_line = expected_close[rank].as_str();
            let e_line = expected_evict[rank].as_str();
            sc.spawn(move || {
                for _ in 0..ROUNDS {
                    b.wait();
                    write_single_line(&mut f, e_line);
                    b.wait();
                    write_single_line(&mut f, c_line);
                }
            });
        }
    });
    drop(base_file);
    let file_text = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_log_clean(&file_text, ROUNDS, "shared_file");

    // 2. Shared OS pipe (`<= PIPE_BUF` atomic writes across 4 concurrent writers).
    let (mut pipe_r, pipe_w) = std::io::pipe().unwrap();
    let pipe_rounds = 200;
    let pipe_barrier = Arc::new(std::sync::Barrier::new(STAGES));
    let reader = std::thread::spawn(move || {
        let mut s = String::new();
        pipe_r.read_to_string(&mut s).unwrap();
        s
    });
    std::thread::scope(|sc| {
        for rank in 0..STAGES {
            let mut w = pipe_w.try_clone().unwrap();
            let b = Arc::clone(&pipe_barrier);
            let c_line = expected_close[rank].as_str();
            let e_line = expected_evict[rank].as_str();
            sc.spawn(move || {
                for _ in 0..pipe_rounds {
                    b.wait();
                    write_single_line(&mut w, e_line);
                    b.wait();
                    write_single_line(&mut w, c_line);
                }
            });
        }
        drop(pipe_w);
    });
    let pipe_text = reader.join().unwrap();
    assert_log_clean(&pipe_text, pipe_rounds, "shared_pipe");
}

#[test]
fn the_borders_are_double_buffered_only_where_that_is_asked_for() {
    assert_eq!(border_buffers_wanted(None), Ok(1));
    assert_eq!(border_buffers_wanted(Some("0")), Ok(1));
    assert_eq!(border_buffers_wanted(Some("1")), Ok(2));
    for other in ["", "2", "true"] {
        assert!(border_buffers_wanted(Some(other)).unwrap_err().contains(ASYNC_BORDERS_ENV));
    }
}

/// The setting alone decides, whatever the formats of the load: `0` leaves all four Flash stages
/// with the one buffer of their arena, `1` gives each hop a second one.
#[test]
fn the_border_setting_holds_on_every_flash_stage_in_bf16_and_in_fp8() {
    let flash = flash_spec_for_tests();
    let all_fp8 = FormatVars { fp8: Some("1"), draft_head: Some("full-fp8"), dense: Some("fp8"), ..FormatVars::default() };
    for vars in [FormatVars::default(), all_fp8] {
        let formats = StageFormats::resolve(&flash, vars).unwrap();
        let mut state = flash.default_state_opts(131_072, 4);
        if formats.fp8_mode {
            state = state.with_cache_formats(Some(KvCacheFormat::Fp8Group128F32Scale), Some(IndexerCacheFormat::Fp8Group128));
        }
        let budgets = (0..4)
            .map(|r| CardBudget::test_hl225(PciAddr::parse(&format!("0000:4{r}:00.0")).unwrap()))
            .collect();
        let opts = SpecPlacementOpts {
            state,
            max_step_rows: 8,
            tile_rows: 1024,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        };
        let placement =
            plan_placement(&PlacementRequest::from_spec_with_formats(&flash, opts, budgets, &formats).unwrap()).unwrap();
        for stage in &placement.stages {
            let arena =
                StageArenaPlan::plan_with_formats(&flash, &placement, stage, state, 1024, 2, 8, &formats).unwrap();
            for (value, two) in [(None, false), (Some("0"), false), (Some("1"), true)] {
                let layout = BorderBanksLayout::plan(&arena, border_buffers_wanted(value).unwrap()).unwrap();
                assert_eq!(layout.is_some(), two, "stage {} {value:?} {vars:?}", stage.rank);
                let Some(l) = layout else { continue };
                assert_eq!((l.tile_rx.is_some(), l.step_rx.is_some()), (stage.rank > 0, stage.rank > 0));
                assert_eq!((l.tile_tx.is_some(), l.step_tx.is_some()), (stage.rank < 3, stage.rank < 3));
            }
        }
    }
}

#[test]
fn border_banks_layout_plans_disjoint_checked_hbm_and_valid_edma_for_nano_and_flash() {
    // 1. Single-card Nano: zero extra HBM (`BorderBanksLayout::plan == Ok(None)`).
    let nano = nano_spec_for_tests();
    let nano_pci = PciAddr::parse("10:00.0").unwrap();
    let nano_opts = nano.default_state_opts(16_384, 1);
    let nano_req = PlacementRequest::from_spec(
        &nano,
        SpecPlacementOpts {
            state: nano_opts,
            max_step_rows: 8,
            tile_rows: 256,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: true,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        vec![CardBudget::from_dram_bytes(nano_pci, 96 << 30, false)],
    )
    .unwrap();
    let nano_pl = plan_placement(&nano_req).unwrap();
    let nano_arena = StageArenaPlan::plan(&nano, &nano_pl, &nano_pl.stages[0], nano_opts, 256, 2, 8).unwrap();
    assert!(nano_arena.step_mem.is_none());
    assert_eq!(insight::radar_scratch(&nano_arena), nano_arena.scratch);
    assert_eq!(BorderBanksLayout::plan(&nano_arena, 2).unwrap(), None);

    // 2. 4-card Flash-422B (both BF16 KV and FP8 KV): verify all 4 stages have disjoint,
    //    128B-aligned, checked_hbm-verified 2-bank spans and compile valid EdmaTransfer::linear DAGs.
    let flash = flash_spec_for_tests();
    for kv_fmt in [KvCacheFormat::Bf16, KvCacheFormat::Fp8Group128F32Scale] {
        let mut opts = flash.default_state_opts(131_072, 2);
        opts.kv_format = kv_fmt;
        let budgets: Vec<CardBudget> = (0..4)
            .map(|r| {
                let pci = PciAddr::parse(&format!("0000:{:02x}:00.0", 0x40 + r)).unwrap();
                CardBudget::from_dram_bytes(pci, 96 << 30, false)
            })
            .collect();
        let req = PlacementRequest::from_spec(
            &flash,
            SpecPlacementOpts {
                state: opts,
                max_step_rows: 8,
                tile_rows: STAGE_MAX_WIDE_SUB_ROWS,
                prefix_slots: 0,
                include_vision: false,
                include_mtp: true,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: 2,
            },
            budgets,
        )
        .unwrap();
        let pl = plan_placement(&req).unwrap();
        for rank in 0..4 {
            let arena = StageArenaPlan::plan(
                &flash,
                &pl,
                &pl.stages[rank],
                opts,
                STAGE_MAX_WIDE_SUB_ROWS,
                2,
                8,
            )
            .unwrap();
            let radar = insight::radar_scratch(&arena);
            assert_eq!(radar, arena.step_mem.as_ref().unwrap().scratch);
            assert!(radar.bytes > 0);
            assert!(radar.offset + radar.bytes <= arena.scratch.offset
                || arena.scratch.offset + arena.scratch.bytes <= radar.offset);
            // One buffer takes no memory of its own: the borders of the arena are the transport's.
            let buffers = border_buffers_wanted(Some("0")).unwrap();
            assert_eq!(BorderBanksLayout::plan(&arena, buffers).unwrap(), None);
            let buffers = border_buffers_wanted(Some("1")).unwrap();
            let layout = BorderBanksLayout::plan(&arena, buffers).unwrap().expect("Flash stage needs 2-bank layout");
            assert_eq!(layout.tile_rx.is_some(), rank > 0);
            assert_eq!(layout.step_rx.is_some(), rank > 0);
            assert_eq!(layout.tile_tx.is_some(), rank < 3);
            assert_eq!(layout.step_tx.is_some(), rank < 3);
            assert_eq!(layout.total_bytes % 4096, 0);

            // Verify pairwise disjointness & 128B alignment across all allocated slices.
            let mut intervals = Vec::new();
            for opt in [layout.tile_rx, layout.tile_tx, layout.step_rx, layout.step_tx] {
                if let Some(pair) = opt {
                    for sl in pair {
                        assert_eq!(sl.offset % CACHE_LINE, 0);
                        assert_eq!(sl.bytes % CACHE_LINE, 0);
                        assert!(sl.offset + sl.bytes <= layout.total_bytes);
                        intervals.push((sl.offset, sl.offset + sl.bytes));
                    }
                }
            }
            intervals.sort_by_key(|&(a, _)| a);
            for w in intervals.windows(2) {
                assert!(w[0].1 <= w[1].0, "overlapping border bank slices {w:?}");
            }

            // Compile real Gaudi 2 EdmaTransfer::linear staging DAGs across arena_buf <-> border_banks_buf!
            let arena_backing = Arena::hbm(0x1001_6008_0000_0000, arena.total_hbm_bytes)
                .unwrap()
                .backing();
            let banks_addr = (0x1001_6008_0000_0000 + arena.total_hbm_bytes).next_multiple_of(1 << 20);
            let banks_backing = Arena::hbm(banks_addr, layout.total_bytes).unwrap().backing();
            let commands = Arena::hbm(0x1001_60fc_5000_0000, 16 << 20).unwrap().backing();
            let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();

            for (is_step, rows) in [(false, 1u32), (false, 1024), (true, 1), (true, 8)] {
                let bytes = arena.border_token_bytes * u64::from(rows);
                let aligned = bytes.next_multiple_of(CACHE_LINE);
                for bank in [BorderBank::ZERO, BorderBank::ONE] {
                    for outgoing in [false, true] {
                        if (!outgoing && rank == 0) || (outgoing && rank == 3) {
                            assert!(layout.slice(bank, outgoing, is_step).is_err());
                            continue;
                        }
                        let bsl = layout.slice(bank, outgoing, is_step).unwrap();
                        let checked = CardSpan::checked_hbm(banks_addr + bsl.offset, 1, bsl.offset, bytes).unwrap();
                        assert_eq!(checked.buffer_id, 1);
                        let csl = match (is_step, outgoing, &arena.step_mem) {
                            (true, false, Some(m)) => m.border_rx,
                            (true, true, Some(m)) => m.border_tx,
                            (_, false, _) => arena.border_rx,
                            (_, true, _) => arena.border_tx,
                        };
                        let b_sp = banks_backing.subspan(bsl.offset, aligned).unwrap();
                        let c_sp = arena_backing.subspan(csl.offset, aligned).unwrap();
                        let (src, dst) = if outgoing { (c_sp, b_sp) } else { (b_sp, c_sp) };
                        let edma = EdmaTransfer::linear(src, dst, aligned as u32, Element::Bf16).unwrap();
                        let node = Node { op: Operation::Edma(edma), after: vec![] };
                        let dag = Dag::new(&[node], &[arena_backing, banks_backing], commands, &[], &pool).unwrap();
                        assert!(dag.increments() > 0 && dag.increments() < STOCK_COMPLETION_DEPTH);
                    }
                }
            }
        }
    }
}

#[test]
fn validate_live_transport_launch_never_silently_downgrades_roce() {
    let mods = [Some(0u8), Some(1), Some(2), Some(3)];
    assert_eq!(
        validate_live_transport_launch(1, TransportKind::HostMemory, false, &[Some(0)], 0).unwrap(),
        TransportKind::SingleCard
    );
    assert_eq!(
        validate_live_transport_launch(4, TransportKind::HostMemory, false, &mods, 0).unwrap(),
        TransportKind::HostMemory
    );
    // Opt-in RoCEv2 without flag -> refused before opening any card.
    for kind in [TransportKind::NicRawDb, TransportKind::NicWtd, TransportKind::VendorNicFw] {
        let e = validate_live_transport_launch(4, kind, false, &mods, 8).unwrap_err();
        assert!(e.contains("off by default"), "{kind:?}: {e}");
    }
    // Opt-in RoCEv2 with flag -> NEVER silently downgrades to HostMemory!
    let e_uverbs = validate_live_transport_launch(4, TransportKind::NicRawDb, true, &mods, 0).unwrap_err();
    assert!(e_uverbs.contains("uverbs"), "{e_uverbs}");
    let e_rawdb = validate_live_transport_launch(4, TransportKind::NicRawDb, true, &mods, 8).unwrap_err();
    assert!(
        e_rawdb.contains(&crate::engine::multi_card::transport::LIVE_SDK_REV[..8])
            && e_rawdb.contains("single-process ExchangeSession")
            && e_rawdb.contains("never silently downgrading"),
        "{e_rawdb}"
    );
    let e_wtd = validate_live_transport_launch(4, TransportKind::NicWtd, true, &mods, 8).unwrap_err();
    assert!(e_wtd.contains("nic-up-wtd"), "{e_wtd}");
    let e_vendor = validate_live_transport_launch(4, TransportKind::VendorNicFw, true, &mods, 8).unwrap_err();
    assert!(e_vendor.contains("libSynapse"), "{e_vendor}");
}

#[test]
fn try_argmax_from_lists_decides_normal_rows_and_falls_back_on_ties_or_nonfinite() {
    let vocab = 1024usize;
    let mut row0 = vec![crate::fp8::f32_to_bf16_rne(-2.0); vocab];
    row0[777] = crate::fp8::f32_to_bf16_rne(5.5);
    let mut row1 = vec![crate::fp8::f32_to_bf16_rne(-1.0); vocab];
    row1[300] = crate::fp8::f32_to_bf16_rne(4.0);
    row1[300 + 128] = crate::fp8::f32_to_bf16_rne(4.0); // tie -> lowest index (300) wins!

    let mut lists = Vec::new();
    lists.extend_from_slice(&direct_row_list::list_of(&row0));
    lists.extend_from_slice(&direct_row_list::list_of(&row1));
    assert_eq!(try_argmax_from_lists(&lists, 2, vocab as u32).unwrap(), Some(vec![777, 300]));

    // Non-finite score forces None so the caller falls back to full row scan + nonfinite check.
    let mut bad_row = vec![crate::fp8::f32_to_bf16_rne(0.0); vocab];
    bad_row[42] = 0x7FC0; // BF16 NaN
    let bad_list = direct_row_list::list_of(&bad_row);
    assert_eq!(try_argmax_from_lists(&bad_list, 1, vocab as u32).unwrap(), None);
}

/// Host command-page pool simulation across `8K -> 31K -> 131K -> 261K -> 1M` on BOTH Nano-95B
/// (1 card, 28 MoE blocks) and Flash-422B (4 cards, worst rank 2 with 10 MoE blocks) using exact
/// host-measured `Dag::tiled_window_pages` footprints:
/// - Proves exact page conservation (`used + free == STOCK_SHARED_PAGES == 32,766` and
///   `used == fixed + sum(prefill) + sum(wide_moe) + sum(decode)`) at every allocation/release.
/// - Compares `GAUDIUM_NEMO_PREFILL_POOL_PIN=0` (reproducing the real `wide_moe_cache` eviction
///   storms on Nano `T=2048` at `31K`, Nano `T=4096` at `8K`, and Flash `T=2048 H=64` at `261K`)
///   against `GAUDIUM_NEMO_PREFILL_POOL_PIN=1`, proving **0 `wide_moe_cache` evictions**, **0
///   `decode_cache` evictions**, and clean `prepare_ahead` throttling whenever keeping `>= 2`
///   prefill buckets would encroach on `wide_moe_cache` + `decode_reserve`.
#[test]
fn prefill_pool_pin_zero_wide_moe_evictions_nano_and_flash_8k_to_1m() {
    use crate::engine::multi_card::program_cache::{
        ctx_bucket_for, PreparedProgramCache, DEFAULT_CACHE_CAPACITY,
        MIN_FREE_CMD_PAGES_FOR_COMPILE,
    };
    use crate::engine::multi_card::sram_guard::SramFlightGuard;
    use crate::engine::nemochonk::cards::prefill_cache::DEFAULT_PREFILL_CACHE_CAPACITY;
    use crate::engine::nemochonk::runtime::engine::POOL_PIN_DECODE_RESERVE_PAGES;

    const POOL_PAGES: usize = (g2cf_exec::runtime::dag::MAX_STOCK_SHARED_BYTES / 4096) as usize;
    assert_eq!(POOL_PAGES, 32_766);

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct SimPrefillKey {
        sub_rows: u32,
        ctx_bucket: u32,
        want_last_row_head: bool,
    }
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct SimWideKey {
        block_idx: usize,
        sub_rows: u32,
    }

    struct SimPool {
        cap: usize,
        used: usize,
        peak_used: usize,
    }
    impl SimPool {
        fn new(cap: usize) -> Self {
            Self { cap, used: 0, peak_used: 0 }
        }
        fn free(&self) -> usize {
            self.cap - self.used
        }
        fn alloc(&mut self, pages: usize) -> Result<usize, String> {
            if pages > self.free() {
                return Err(format!("OOM: need {pages} > free {}", self.free()));
            }
            self.used += pages;
            self.peak_used = self.peak_used.max(self.used);
            Ok(pages)
        }
        fn release(&mut self, pages: usize) {
            assert!(self.used >= pages, "double-free: used={} < pages={pages}", self.used);
            self.used -= pages;
        }
    }

    struct Scenario {
        label: &'static str,
        tile_rows: u32,
        slot_h: u32,
        n_moe: usize,
        moe_pages_per_blk: usize,
        /// Host-measured `Dag::tiled_window_pages` for `prefill_cache` at (8K, 32K, 131K, 262K, 1M).
        pf_pages: [usize; 5],
        /// Prompt lengths to sweep sequentially (`<=` max single-bucket-admitted context).
        prompts: &'static [usize],
    }

    let scenarios = [
        Scenario {
            label: "Nano-95B",
            tile_rows: 1_024,
            slot_h: 32,
            n_moe: 28,
            moe_pages_per_blk: 155,
            pf_pages: [3_766, 3_766, 4_742, 5_718, 11_862],
            prompts: &[8_192, 31_744, 131_072, 261_120, 1_048_576],
        },
        Scenario {
            label: "Nano-95B",
            tile_rows: 2_048,
            slot_h: 32,
            n_moe: 28,
            moe_pages_per_blk: 217,
            pf_pages: [7_518, 7_518, 9_470, 11_422, 23_710],
            prompts: &[8_192, 31_744, 131_072, 261_120, 1_048_576],
        },
        Scenario {
            label: "Nano-95B",
            tile_rows: 4_096,
            slot_h: 32,
            n_moe: 28,
            moe_pages_per_blk: 334,
            pf_pages: [15_022, 15_022, 18_926, 22_830, 47_406],
            // Single active bucket + 28*334 + 2048 fits cleanly through 131K (30,326 / 32,766).
            prompts: &[8_192, 31_744, 131_072],
        },
        Scenario {
            label: "Flash-422B(r2)",
            tile_rows: 1_024,
            slot_h: 32,
            n_moe: 10,
            moe_pages_per_blk: 878,
            pf_pages: [2_554, 2_554, 2_914, 3_286, 5_590],
            prompts: &[8_192, 31_744, 131_072, 261_120, 1_048_576],
        },
        Scenario {
            label: "Flash-422B(r2)",
            tile_rows: 2_048,
            slot_h: 32,
            n_moe: 10,
            moe_pages_per_blk: 1_222,
            pf_pages: [5_107, 5_107, 5_827, 6_571, 11_179],
            prompts: &[8_192, 31_744, 131_072, 261_120, 1_048_576],
        },
        Scenario {
            label: "Flash-422B(r2)",
            tile_rows: 2_048,
            slot_h: 64,
            n_moe: 10,
            moe_pages_per_blk: 1_683,
            pf_pages: [5_107, 5_107, 5_827, 6_571, 11_179],
            prompts: &[8_192, 31_744, 131_072, 261_120, 1_048_576],
        },
        Scenario {
            label: "Flash-422B(r2)",
            tile_rows: 4_096,
            slot_h: 32,
            n_moe: 10,
            moe_pages_per_blk: 1_912,
            pf_pages: [10_213, 10_213, 11_653, 13_141, 22_357],
            // Single active bucket + 10*1912 + 2048 fits cleanly through 32K (31,381 / 32,766).
            prompts: &[8_192, 31_744],
        },
    ];

    let pf_size_for = |sc: &Scenario, ctx_bucket: u32| -> usize {
        if ctx_bucket <= 8_192 {
            sc.pf_pages[0]
        } else if ctx_bucket <= 32_768 {
            sc.pf_pages[1]
        } else if ctx_bucket <= 131_072 {
            sc.pf_pages[2]
        } else if ctx_bucket <= 262_144 {
            sc.pf_pages[3]
        } else {
            sc.pf_pages[4]
        }
    };

    let decode_reserve = POOL_PIN_DECODE_RESERVE_PAGES as usize;
    let decode_entries_pages: [usize; 4] = [320, 320, 320, 320]; // 1,280 pages resident decode_cache

    let run_sim = |sc: &Scenario, pool_pin: bool| -> (u64, u64, u64, usize, usize) {
        let mut pool = SimPool::new(POOL_PAGES);
        let flight = SramFlightGuard::new();
        let mut prefill_cache: PreparedProgramCache<SimPrefillKey, usize> =
            PreparedProgramCache::new(DEFAULT_PREFILL_CACHE_CAPACITY);
        let mut wide_moe_cache: PreparedProgramCache<SimWideKey, usize> =
            PreparedProgramCache::new(64);
        let mut decode_cache: PreparedProgramCache<u32, usize> =
            PreparedProgramCache::new(DEFAULT_CACHE_CAPACITY);
        let all_moe_p = sc.n_moe * sc.moe_pages_per_blk;
        let mut ahead_throttled = 0usize;

        let check_conservation = |pool: &SimPool,
                                  pf: &PreparedProgramCache<SimPrefillKey, usize>,
                                  wm: &PreparedProgramCache<SimWideKey, usize>,
                                  dc: &PreparedProgramCache<u32, usize>| {
            let sum_pf: usize = pf.iter().map(|(_, &p)| p).sum();
            let sum_wm: usize = wm.iter().map(|(_, &p)| p).sum();
            let sum_dc: usize = dc.iter().map(|(_, &p)| p).sum();
            assert_eq!(
                pool.used,
                sum_pf + sum_wm + sum_dc,
                "{} T={} pin={pool_pin}: pool page conservation violated",
                sc.label,
                sc.tile_rows
            );
            assert_eq!(pool.used + pool.free(), POOL_PAGES);
        };

        // Load-time decode_cache warm (1,280 pages).
        for (i, &p) in decode_entries_pages.iter().enumerate() {
            let alloc = pool.alloc(p).unwrap();
            decode_cache
                .try_insert_miss(i as u32, alloc, &[], |old| pool.release(old))
                .unwrap();
        }
        check_conservation(&pool, &prefill_cache, &wide_moe_cache, &decode_cache);

        // Load-time prewarm: bucket 0 + all wide_moe_cache entries.
        let b0 = ctx_bucket_for(u64::from(sc.tile_rows), 1_048_576).unwrap();
        let p0 = pf_size_for(sc, b0);
        let k0 = SimPrefillKey { sub_rows: sc.tile_rows, ctx_bucket: b0, want_last_row_head: true };
        let a0 = pool.alloc(p0).unwrap();
        prefill_cache
            .try_insert_miss(k0, a0, &[], |old| pool.release(old))
            .unwrap();
        for blk in 0..sc.n_moe {
            let aw = pool.alloc(sc.moe_pages_per_blk).unwrap();
            wide_moe_cache
                .try_insert_miss(SimWideKey { block_idx: blk, sub_rows: sc.tile_rows }, aw, &[], |old| {
                    pool.release(old)
                })
                .unwrap();
        }
        check_conservation(&pool, &prefill_cache, &wide_moe_cache, &decode_cache);

        // Sweep prompts 8K -> 31K -> 131K -> 261K -> 1M, simulating tile execution, speculative
        // prepare_ahead on the next bucket, and interleaved decode steps.
        for &prompt_len in sc.prompts {
            let n_tiles = prompt_len / (sc.tile_rows as usize);
            for ti in 0..n_tiles {
                let cur_pos = (ti * (sc.tile_rows as usize)) as u64;
                let active_toks = cur_pos + u64::from(sc.tile_rows);
                let bucket = ctx_bucket_for(active_toks, 1_048_576).unwrap();
                let is_last_tile = ti + 1 == n_tiles;
                let key = SimPrefillKey {
                    sub_rows: sc.tile_rows,
                    ctx_bucket: bucket,
                    want_last_row_head: is_last_tile,
                };
                let need_pf = pf_size_for(sc, bucket);

                // 1. Ensure prefill_cache entry.
                if !prefill_cache.contains(&key) {
                    if pool_pin {
                        let wide_res: usize = wide_moe_cache.iter().map(|(_, &p)| p).sum();
                        let dec_res: usize = decode_cache.iter().map(|(_, &p)| p).sum();
                        let target = prefill_pool_pin_target_free(
                            need_pf,
                            all_moe_p,
                            wide_res,
                            decode_reserve,
                            dec_res,
                        );
                        let chk = reclaim_prefill_only_for_pool_pin(
                            &mut prefill_cache,
                            &flight,
                            &[],
                            |_| false,
                            &mut pool,
                            |s| s.free(),
                            target,
                            |s, old| s.release(old),
                        )
                        .unwrap();
                        assert!(
                            chk.fits_without_touching_pinned_caches,
                            "{} T={} H={} ctx={bucket}: pool_pin target={target} > free={} after prefill-only reclaim",
                            sc.label,
                            sc.tile_rows,
                            sc.slot_h,
                            pool.free()
                        );
                    } else {
                        // Legacy path: only checks MIN_FREE_CMD_PAGES_FOR_COMPILE with age-ordered eviction,
                        // then falls back to releasing ALL caches (including wide_moe_cache!) on OOM.
                        let _ = wide_moe_cache
                            .make_room_by_age_if_idle(
                                &mut prefill_cache,
                                &flight,
                                &[],
                                &[],
                                &mut pool,
                                |s| s.free() >= MIN_FREE_CMD_PAGES_FOR_COMPILE,
                                |s, old| s.release(old),
                                |s, old| s.release(old),
                            )
                            .unwrap();
                        if pool.free() < need_pf {
                            let _ = wide_moe_cache.release_unpinned_if_idle(&flight, &[], |old| pool.release(old)).unwrap();
                            let _ = prefill_cache.release_unpinned_if_idle(&flight, &[], |old| pool.release(old)).unwrap();
                            let _ = decode_cache.release_unpinned_if_idle(&flight, &[], |old| pool.release(old)).unwrap();
                        }
                    }
                    let alloc = pool.alloc(need_pf).unwrap();
                    prefill_cache
                        .try_insert_miss(key, alloc, &[], |old| pool.release(old))
                        .unwrap();
                } else {
                    let _ = prefill_cache.get_hit(&key);
                }
                check_conservation(&pool, &prefill_cache, &wide_moe_cache, &decode_cache);

                // 2. Execute tile with active prefill entry pinned, checking every wide_moe block
                //    AND testing speculative prepare_ahead for the next tile while `key` is pinned!
                prefill_cache.pin(key);
                for blk in 0..sc.n_moe {
                    let wk = SimWideKey { block_idx: blk, sub_rows: sc.tile_rows };
                    if !wide_moe_cache.contains(&wk) {
                        if pool.free() < sc.moe_pages_per_blk {
                            let _ = prefill_cache
                                .make_room_if_idle(
                                    &flight,
                                    &[],
                                    &mut pool,
                                    |s| s.free() >= sc.moe_pages_per_blk,
                                    |s, old| s.release(old),
                                )
                                .unwrap();
                        }
                        let aw = pool.alloc(sc.moe_pages_per_blk).unwrap();
                        wide_moe_cache
                            .try_insert_miss(wk, aw, &[], |old| pool.release(old))
                            .unwrap();
                    } else {
                        let _ = wide_moe_cache.get_hit(&wk);
                    }
                }

                // Speculative prepare_ahead probe for the next tile while `key` is still pinned:
                if pool_pin && ti + 1 < n_tiles {
                    let next_active = active_toks + u64::from(sc.tile_rows);
                    let next_bucket = ctx_bucket_for(next_active, 1_048_576).unwrap();
                    let next_key = SimPrefillKey {
                        sub_rows: sc.tile_rows,
                        ctx_bucket: next_bucket,
                        want_last_row_head: ti + 2 == n_tiles,
                    };
                    if !prefill_cache.contains(&next_key) {
                        let next_pf = pf_size_for(sc, next_bucket);
                        let wide_res: usize = wide_moe_cache.iter().map(|(_, &p)| p).sum();
                        let dec_res: usize = decode_cache.iter().map(|(_, &p)| p).sum();
                        let target = prefill_pool_pin_target_free(
                            next_pf,
                            all_moe_p,
                            wide_res,
                            decode_reserve,
                            dec_res,
                        );
                        let chk = reclaim_prefill_only_for_pool_pin(
                            &mut prefill_cache,
                            &flight,
                            &[],
                            |_| false,
                            &mut pool,
                            |s| s.free(),
                            target,
                            |s, old| s.release(old),
                        )
                        .unwrap();
                        if !chk.fits_without_touching_pinned_caches {
                            // Throttled cleanly without evicting wide_moe_cache or decode_cache!
                            ahead_throttled += 1;
                        } else {
                            let alloc = pool.alloc(next_pf).unwrap();
                            prefill_cache
                                .try_insert_miss(next_key, alloc, &[], |old| pool.release(old))
                                .unwrap();
                        }
                    }
                }
                prefill_cache.unpin(key);
                check_conservation(&pool, &prefill_cache, &wide_moe_cache, &decode_cache);
            }

            // 3. Interleaved decode steps after each prompt (hit decode_cache!).
            for dk in 0..4u32 {
                if !decode_cache.contains(&dk) {
                    let need_d = decode_entries_pages[dk as usize];
                    if pool.free() < need_d {
                        let _ = prefill_cache
                            .make_room_if_idle(
                                &flight,
                                &[],
                                &mut pool,
                                |s| s.free() >= need_d,
                                |s, old| s.release(old),
                            )
                            .unwrap();
                    }
                    let ad = pool.alloc(need_d).unwrap();
                    decode_cache
                        .try_insert_miss(dk, ad, &[], |old| pool.release(old))
                        .unwrap();
                } else {
                    let _ = decode_cache.get_hit(&dk);
                }
            }
            check_conservation(&pool, &prefill_cache, &wide_moe_cache, &decode_cache);
        }

        let res = (
            wide_moe_cache.stats().evictions,
            decode_cache.stats().evictions,
            prefill_cache.stats().evictions,
            pool.peak_used,
            ahead_throttled,
        );
        // Teardown releases every single page back to 0!
        prefill_cache.release_all(|p| pool.release(p));
        wide_moe_cache.release_all(|p| pool.release(p));
        decode_cache.release_all(|p| pool.release(p));
        assert_eq!(pool.used, 0, "teardown must return every single command page");
        res
    };

    for sc in &scenarios {
        let (off_wm, off_dc, off_pf, off_peak, _) = run_sim(sc, false);
        let (on_wm, on_dc, on_pf, on_peak, throttled) = run_sim(sc, true);
        eprintln!(
            "POOL-PIN-SIM {:<14} T={:4} H={:2} max_ctx={:7}: OFF(wm_ev={:3} dec_ev={:2} pf_ev={:2} peak={:5}) -> ON(wm_ev={:2} dec_ev={:2} pf_ev={:2} peak={:5}/32766 ahead_throttled={})",
            sc.label,
            sc.tile_rows,
            sc.slot_h,
            *sc.prompts.last().unwrap(),
            off_wm,
            off_dc,
            off_pf,
            off_peak,
            on_wm,
            on_dc,
            on_pf,
            on_peak,
            throttled,
        );
        assert_eq!(on_wm, 0, "{} T={} H={}: PREFILL_POOL_PIN=1 must have 0 wide_moe evictions", sc.label, sc.tile_rows, sc.slot_h);
        assert_eq!(on_dc, 0, "{} T={} H={}: PREFILL_POOL_PIN=1 must have 0 decode evictions", sc.label, sc.tile_rows, sc.slot_h);
        assert!(on_peak <= POOL_PAGES, "peak {on_peak} exceeded {POOL_PAGES}");
        // Verify legacy path actually reproduces the real wide_moe eviction storms on all multi-bucket
        // 131K..1M sweeps (10..280 evictions -> 0), and prepare_ahead throttles on every tight T>=2048 case!
        if sc.prompts.len() >= 3 {
            assert!(
                off_wm > 0,
                "{} T={} H={}: legacy PREFILL_POOL_PIN=0 expected wide_moe evictions, got 0",
                sc.label,
                sc.tile_rows,
                sc.slot_h
            );
        }
        if sc.tile_rows >= 2_048 {
            assert!(
                throttled > 0,
                "{} T={} H={}: expected prepare_ahead throttling when keeping >=2 buckets exceeds pinned budget",
                sc.label,
                sc.tile_rows,
                sc.slot_h
            );
        }
    }
}

#[test]
fn masked_prefill_reuses_one_expert_width_across_measured_sequence() {
    use crate::engine::nemochonk::runtime::scheduler::plan_prompt_tile;
    for blocks in [0..28, 0..12, 12..24, 24..36, 36..48] {
        let mut wide = PreparedProgramCache::new(192);
        let mut tiles = PreparedProgramCache::new(24);
        let flight = SramFlightGuard::new();
        for len in [1009, 8181, 32506, 32768] {
            let mut start = 0;
            let before = (tiles.stats().misses, wide.stats().misses);
            while start < len {
                let (n, _) = plan_prompt_tile(start, len, 1024, false, true, true, None);
                let width = prefill::masked_width(n as u32, 1024);
                assert_eq!(width, 1024);
                let (mut key, plan, keys) = expert_tile(width, blocks.clone());
                key.ctx_bucket = ctx_bucket_for((start + n) as u64, 32768).unwrap();
                if tiles.get_hit(&key).is_none() {
                    tiles.try_insert_miss(key, plan, &[], |_| panic!("tile eviction")).ok().unwrap();
                }
                for k in keys {
                    if wide.get_hit(&k).is_none() {
                        cache_wide_moe(&mut wide, &tiles, &flight, k, k, |_| panic!("expert eviction")).unwrap();
                    }
                }
                start += n;
            }
            if len == 32768 {
                assert_eq!(before, (tiles.stats().misses, wide.stats().misses));
            }
        }
        assert_eq!(tiles.stats().entries, 3);
        assert_eq!(wide.stats().entries, blocks.len());
        assert_eq!((tiles.stats().evictions, wide.stats().evictions), (0, 0));
    }
    for n in 1..=1024 {
        let width = prefill::masked_width(n, 1024);
        assert_eq!(width, if n <= 16 { n } else { n.next_power_of_two() });
        assert_eq!(prefill::masked_width(n, n), n);
    }
}

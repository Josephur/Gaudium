//! Encode the actual stock windows of one stage, including every expert.
//! Use the existing chain placement for both native and priority orders.
use super::super::order::PrefillDagOrder as Reading;
use super::*;
use crate::engine::nemochonk::{
    cards::{
        decode_cache::{
            ctx_bucket_for, open_wide_moe_schedule, plan_cached_mtp_program, DecodeProgramKey,
            MtpDecodeUnit, MtpDraftHeadMode, MtpProgramKey, MtpProgramKind, StageDecodeUnit,
        },
        decode_stage_join::{bind_stage_v2_weights, plan_unified_stage_writing, StageOrder},
    },
    experts::moe::MtpMoeConfig,
    spec::NemoChonkSpec,
    state::BoundLaneState,
};
use g2cf_exec::packets::dag::Node;

#[test]
fn dag_sched_stock_pages_nano() {
    check_stage("Nano-95B", nano_spec_for_tests(), 1, 8_192, 0, false, true, Check::Census);
}

#[test]
fn dag_sched_stock_pages_flash() {
    std::thread::scope(|scope| {
        for rank in 0..4 {
            scope.spawn(move || {
                check_stage("Flash-422B", flash_spec_for_tests(), 4, 8_192, rank, false, true, Check::Census)
            });
        }
    });
}

fn pages(nodes: &[Node], reuse: &[Span]) -> usize {
    Dag::tiled_window_pages(nodes, reuse, STOCK_COMPLETION_DEPTH).unwrap()
}

fn checked(nodes: &[Node], issued: &[Node], data: &[Span], reuse: &[Span]) -> usize {
    verify::permutation(nodes, issued);
    let again = Dag::with_tiled_reuse(issued.to_vec(), data, reuse).unwrap();
    assert!(again.iter().zip(issued).all(|(a, b)| a.after == b.after));
    pages(issued, reuse)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn verify_stage(
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    backing: Span,
    sram: Span,
    host: &HostPinnedLauncher<'_>,
    lane: &BoundLaneState,
    gdp: GdpGeometry,
    dsa: DsaGeometry,
    dense: &BTreeMap<usize, DenseFfnConfig>,
    moe: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index: &BTreeMap<usize, usize>,
    sparse_index: &BTreeMap<usize, usize>,
) {
    use crate::engine::nemochonk::cards::placement::check_chain_scratch;
    check_chain_scratch(spec, arena).unwrap();
    let mut tight = arena.clone();
    tight.scratch.bytes /= 2;
    assert!(check_chain_scratch(spec, &tight).is_err());
    assert_eq!(STOCK_SHARED_PAGES, 32_766);
    let data = &[backing, sram];
    let last = arena.rank + 1 == arena.world_size;
    let plans = moe
        .iter()
        .map(|(&k, cfg)| (k, verify::chain::weights(cfg)))
        .collect();
    let weights = bind_stage_v2_weights(arena, backing, &plans).unwrap();
    assert_eq!(weights.len(), moe.len());
    let mtp_pages = |ctx_bucket, kind| {
        let (_, w) = arena.mtp.as_ref().unwrap();
        let geom = DsaGeometry::from_spec(
            spec,
            &spec.mtp.as_ref().unwrap().dsa,
            dsa.kv_format,
            dsa.indexer_format,
        )
        .unwrap();
        let cfg: Vec<_> = w
            .layers
            .iter()
            .map(|(_, l)| MtpMoeConfig::from_spec(spec, l.layer_idx).unwrap())
            .collect();
        let mut count = [0; 7];
        let key = MtpProgramKey {
            lane: 0,
            ctx_bucket,
            kind,
        };
        let p = plan_cached_mtp_program(
            host,
            spec,
            arena,
            backing,
            Some(sram),
            &vec![[true; 2]; cfg.len()],
            lane,
            geom,
            &cfg,
            key,
            true,
            true,
            |_| Ok(()),
        )
        .unwrap();
        for unit in p.units {
            let MtpDecodeUnit::Plain(g) = unit else {
                panic!("unexpected wide draft")
            };
            let nodes = Dag::with_tiled_reuse(g.nodes, data, &g.reuse).unwrap();
            count[0] += pages(&nodes, &g.reuse);
            for (sum, rule) in count[1..].iter_mut().zip([
                StageOrder::PolishBurst,
                StageOrder::PolishShortCover,
                StageOrder::PolishV2Gentle,
                StageOrder::PolishV2TicketLocal,
                StageOrder::PolishV2Burst,
                StageOrder::PolishV2Siblings,
            ]) {
                let issued = rule.for_mtp().issue(nodes.clone()).unwrap();
                *sum += checked(&nodes, &issued, data, &g.reuse);
            }
        }
        count
    };
    let draft_for = |bucket| {
        arena.mtp.as_ref().map_or([0; 7], |(_, w)| {
            let head_mode = MtpDraftHeadMode::of(w, spec.vocab_size);
            let prime = mtp_pages(0, MtpProgramKind::Prime { rows: 3 });
            let decode = mtp_pages(
                bucket,
                MtpProgramKind::DraftChain {
                    depth: 3,
                    head_mode,
                    searched: false,
                },
            );
            let batch = mtp_pages(0, MtpProgramKind::PrimeBatch { rows: 1024 });
            eprintln!(
                "DRAFT cards={} prime={prime:?} decode={decode:?} batch={batch:?}",
                arena.world_size
            );
            std::array::from_fn(|i| prime[i] + decode[i] + batch[i])
        })
    };
    let draft = draft_for(8192);
    assert!(draft.iter().all(|&v| (v > 0) == last));
    let writing_for = |bucket| {
        let mut writing = [[0usize; 10]; 4];
        for (out, sub_rows) in writing.iter_mut().zip([1, 4, 8, 16]) {
            let key = DecodeProgramKey {
                lane: 0,
                sub_rows,
                border_row_offset: 0,
                ctx_bucket: bucket,
                want_all_logits: last,
                expert_class: ExpertClass::Writing,
            };
            let plan = plan_unified_stage_writing(
                host,
                spec,
                arena,
                backing,
                Some(sram),
                lane,
                gdp,
                dsa,
                dense,
                moe,
                &weights,
                gdp_index,
                sparse_index,
                key,
                true,
                None,
                |_| Ok(()),
            )
            .unwrap();
            // A long scan can push the final head into separate, listed
            // programs. The writing compiler binds these without tiled reuse.
            for head in plan.head_chunks {
                let wired = Dag::with_tiled_dependencies(head, data).unwrap();
                let head_pages = pages(&wired, &[]);
                for sum in out.iter_mut() {
                    *sum += head_pages;
                }
            }
            for unit in plan.units {
                let StageDecodeUnit::Plain(g) = unit else {
                    panic!("unjoined V2 step")
                };
                let wired = Dag::with_tiled_reuse(g.nodes, data, &g.reuse).unwrap();
                for (sum, order) in out.iter_mut().zip([
                    StageOrder::Listed,
                    StageOrder::LargeGemm,
                    StageOrder::Time,
                    StageOrder::TimeLargeGemm,
                    StageOrder::PolishBurst,
                    StageOrder::PolishShortCover,
                    StageOrder::PolishV2Gentle,
                    StageOrder::PolishV2TicketLocal,
                    StageOrder::PolishV2Burst,
                    StageOrder::PolishV2Siblings,
                ]) {
                    if bucket > 8192
                        && !matches!(
                            order,
                            StageOrder::PolishV2Gentle
                                | StageOrder::PolishV2TicketLocal
                                | StageOrder::PolishV2Burst
                                | StageOrder::PolishV2Siblings
                        )
                    {
                        continue;
                    }
                    let issued = order.issue(wired.clone()).unwrap();
                    *sum += checked(&wired, &issued, data, &g.reuse);
                }
            }
            assert!(out
                .iter()
                .skip(if bucket > 8192 { 6 } else { 0 })
                .all(|&n| n > 0 && n + draft.iter().max().unwrap() < STOCK_SHARED_PAGES));
        }
        writing
    };
    let writing = writing_for(8192);
    // Expert spans are shared across the prompt buckets. Count them once
    // alongside the two warmup buckets through 8K. At longer contexts check
    // the working set for one active bucket, including all four writing widths.
    // Columns are listed, time, feed, short-cover, gentle and the two chained v2 modes.
    let mut experts: BTreeMap<usize, (WideMoeStepSpec, [usize; 7], usize)> = BTreeMap::new();
    let mut retained = [0usize; 7];
    let mut previous_bucket = 0;
    let mut online = [0; 7];
    for tokens in [
        1024, 2048, 4096, 8192, 32768, 65536, 131072, 262144, 524288, 1048576,
    ] {
        let ctx_bucket = ctx_bucket_for(tokens, 1_048_576).unwrap();
        let key = PrefillProgramKey {
            full_only: false,
            lane: 0,
            sub_rows: 1024,
            border_row_offset: 0,
            ctx_bucket,
            state_parity: 0,
            conv_slot_in: 0,
            want_all_hidden: last,
            want_last_row_head: last,
            expert_class: ExpertClass::Reading,
        };
        if ctx_bucket == previous_bucket {
            continue;
        }
        let mut plan = plan_cached_stage_prefill(
            host,
            spec,
            arena,
            backing,
            Some(sram),
            lane,
            gdp,
            dsa,
            dense,
            moe,
            gdp_index,
            sparse_index,
            key,
            true,
            PrefillOptions::default(),
            |_| Ok(()),
        )
        .unwrap();
        if let Some(hidden) = plan.all_hidden {
            let cost = mtp_pages(
                0,
                MtpProgramKind::PrimeFromHbm {
                    masked: false,
                    rows: 1024,
                    h_in_addr: hidden.address(),
                    work_base_addr: plan.block_work.address(),
                },
            );
            assert!(online == [0; 7] || online == cost);
            online = cost;
        }
        let mut sums = [0; 7];
        let mut binds = [0usize; 2];
        // The gentle policy retains the separate SRAM panels. Time-based
        // policies bind the first panel and its prep together at long contexts.
        for dag in &plan.dags {
            if matches!(dag.kind, PrefillDagKind::Compute | PrefillDagKind::AttentionWave) {
                let wired = Dag::with_tiled_reuse(dag.nodes.clone(), data, &dag.reuse).unwrap();
                let issued = Reading::Gentle.issue(wired.clone()).unwrap();
                sums[4] += checked(&wired, &issued, data, &dag.reuse);
            }
        }
        if ctx_bucket <= 8192 {
            retained[4] += sums[4];
        }
        Reading::Time.group(&mut plan.dags).unwrap();
        for dag in plan.dags {
            binds[1] += 1;
            assert!(!dag.first_sram_panel);
            let mut entry = [0usize; 7];
            let mut count = 1;
            let (nodes, reuse) = match dag.kind {
                PrefillDagKind::Compute | PrefillDagKind::AttentionWave => {
                    binds[0] += 1;
                    (dag.nodes, dag.reuse)
                }
                PrefillDagKind::Edma | PrefillDagKind::SplitLoop(_) => panic!("unexpected copy at even wave count"),
                PrefillDagKind::WideMoe(s) => {
                    if let Some(&(spans, costs, count)) = experts.get(&s.block_idx) {
                        assert_eq!(s, spans);
                        binds[0] += count;
                        for (sum, cost) in sums.iter_mut().zip(costs) {
                            *sum += cost;
                        }
                        continue;
                    }
                    let cfg = &moe[&s.block_idx];
                    let (mw, v2) = &weights[&s.block_idx];
                    let sched = open_wide_moe_schedule(
                        ExpertClass::Reading,
                        cfg,
                        s.work_base,
                        None,
                        1024,
                        Some(sram),
                        [true; 2],
                        Some(*v2),
                        false,
                    )
                    .unwrap();
                    count = sched.program_count();
                    binds[0] += count;
                    for i in 0..count {
                        let separate = sched
                            .emit_program(i, host, cfg, mw, s.r_block_in, s.r_post_mixer, s.r_out)
                            .unwrap();
                        let reuse = sched.reuse_spans(i);
                        let wired = Dag::with_tiled_reuse(separate, data, reuse).unwrap();
                        entry[0] += pages(&wired, reuse);
                        let issued = Reading::PolishShortCover.issue(wired.clone()).unwrap();
                        entry[3] += checked(&wired, &issued, data, reuse);
                        let issued = Reading::Gentle.issue(wired.clone()).unwrap();
                        entry[4] += checked(&wired, &issued, data, reuse);
                    }
                    let nodes = sched
                        .emit_prefill_chain(
                            0..sched.program_count(),
                            host,
                            cfg,
                            mw,
                            [s.r_block_in, s.r_post_mixer, s.r_out],
                        )
                        .unwrap();
                    (nodes, sched.reuse_spans(0).to_vec())
                }
            };
            let wired = Dag::with_tiled_reuse(nodes, data, &reuse).unwrap();
            if matches!(dag.kind, PrefillDagKind::Compute | PrefillDagKind::AttentionWave) && ctx_bucket <= 8192 {
                entry[0] = pages(&wired, &reuse);
                let issued = Reading::PolishShortCover.issue(wired.clone()).unwrap();
                entry[3] = checked(&wired, &issued, data, &reuse);
            }
            for (sum, order) in entry[5..]
                .iter_mut()
                .zip([Reading::ChainPolish, Reading::FeedPolish])
            {
                let issued = order.issue(wired.clone()).unwrap();
                *sum = checked(&wired, &issued, data, &reuse);
            }
            if ctx_bucket <= 8192 {
                for (sum, order) in entry[1..3]
                    .iter_mut()
                    .zip([Reading::Time, Reading::FeedMatrix])
                {
                    let issued = order.issue(wired.clone()).unwrap();
                    *sum = checked(&wired, &issued, data, &reuse);
                }
            }
            if let PrefillDagKind::WideMoe(s) = dag.kind {
                experts.insert(s.block_idx, (s, entry, count));
            }
            for i in 0..7 {
                sums[i] += entry[i];
                if ctx_bucket <= 8192 {
                    retained[i] += entry[i];
                }
            }
        }
        previous_bucket = ctx_bucket;
        assert_eq!(experts.len(), moe.len());
        assert!(binds[1] < binds[0]);
        if ctx_bucket > 8192 {
            let wr = writing_for(ctx_bucket);
            let mtp = draft_for(ctx_bucket);
            let total = sums[4..].iter().max().unwrap()
                + wr.iter().map(|a| a[6]).sum::<usize>()
                + mtp[3]
                + online[3];
            // Ticket-local shares its writing and MTP programs between both prefill orders.
            let combinations = [(5, 7, 4), (6, 7, 4), (5, 8, 5), (5, 9, 6)].map(|(p, w, m)| {
                sums[p] + wr.iter().map(|a| a[w]).sum::<usize>() + mtp[m] + online[m]
            });
            assert!(combinations
                .iter()
                .all(|&pages| pages <= STOCK_SHARED_PAGES));
            eprintln!(
                "LONG cards={} rank={} ctx={ctx_bucket} prefill={:?} writing={:?} draft={} total={total} combinations={combinations:?}",
                arena.world_size, arena.rank, &sums[4..], wr.map(|a| a[6]), mtp[3]
            );
            assert!(total <= STOCK_SHARED_PAGES);
            continue;
        }
        let resident = retained.iter().max().unwrap()
            + online.iter().max().unwrap()
            + draft.iter().max().unwrap()
            + writing
                .iter()
                .map(|v| v.iter().max().unwrap())
                .sum::<usize>();
        eprintln!(
            "SCHED cards={} rank={} tokens={tokens} bucket={ctx_bucket} binds={binds:?} \
             prefill={sums:?} retained={retained:?} online={online:?} writing={writing:?} \
             mtp3={draft:?} resident={resident} scratch={}",
            arena.world_size, arena.rank, arena.scratch.bytes
        );
        assert!(resident < STOCK_SHARED_PAGES);
    }
}

//! Compare each joined recording with the separate expert recordings, using
//! actual tile streams and scratch, and a synthetic scan with no dead rows.
use super::*;
use crate::engine::{
    direct_schedule::in_time_order,
    nemochonk::{
        cards::decode_cache::open_wide_moe_schedule,
        experts::weights::{MoeLiveScan, V2Fp8WeightsPlan},
    },
    w4::LiveExpertScan,
};

pub(in super::super) fn weights(cfg: &MoeBlockConfig) -> V2Fp8WeightsPlan {
    let dim = cfg.expert_hidden_dim;
    let scan = MoeLiveScan {
        block_idx: cfg.block_idx,
        d_exp_orig: dim,
        d_exp_live: dim,
        total_w1_tiles: dim / 256 * cfg.num_experts,
        total_w2_pairs: dim / 2 * cfg.num_experts,
        scales_normal: [true; 2],
        min_live: dim,
        max_live: dim,
        sum_live: u64::from(dim) * u64::from(cfg.num_experts),
        experts: vec![
            LiveExpertScan {
                live_j: (0..dim as u16).collect(),
                tiles_live: dim / 256,
                pairs_live: dim / 2,
                blk_off: (0..=dim as i32).step_by(32).collect(),
                l_live4: dim,
                w2_ovf_entries: 1,
                w1_scales_normal: true,
                w2_scales_normal: true,
            };
            cfg.num_experts as usize
        ],
        worth_compacting: false,
    };
    V2Fp8WeightsPlan::from_scan(&cfg.weights_plan, &scan).unwrap()
}

pub(in super::super) fn check(
    dags: &[PlannedPrefillDag],
    cfgs: &BTreeMap<usize, MoeBlockConfig>,
    host: &HostLauncher<'_>,
    sram: Span,
    rows: u32,
    what: &str,
) {
    let steps: Vec<_> = dags
        .iter()
        .filter_map(|d| match d.kind {
            PrefillDagKind::WideMoe(s) => Some(s),
            _ => None,
        })
        .collect();
    let runs = dags
        .chunk_by(|a, b| {
            !matches!(a.kind, PrefillDagKind::WideMoe(_))
                && !matches!(b.kind, PrefillDagKind::WideMoe(_))
        })
        .count();
    let s = steps[0];
    let cfg = &cfgs[&s.block_idx];
    // One representative lowering per stage. All other blocks use the
    // same geometry and slab, with the stream addresses rotated.
    for step in &steps {
        let b = &cfgs[&step.block_idx];
        assert_eq!(
            (
                b.dim,
                b.latent_dim,
                b.expert_hidden_dim,
                b.num_experts,
                b.top_k
            ),
            (
                cfg.dim,
                cfg.latent_dim,
                cfg.expert_hidden_dim,
                cfg.num_experts,
                cfg.top_k
            )
        );
        assert_eq!(s.work_base, step.work_base);
        assert!(!step.r_post_mixer.overlaps(step.r_out));
        for span in [step.r_block_in, step.r_post_mixer, step.r_out] {
            assert!(!span.overlaps(step.work_base));
        }
    }
    let packed = weights(cfg);
    let weights = if rows == 256 {
        packed.expanded().unwrap()
    } else {
        packed
    };
    let slab = Arena::hbm(0x1001_60c0_0000_0000, weights.total_bytes)
        .unwrap()
        .backing();
    let (mw, v2) = weights.bind(slab).unwrap();
    let data = [host.buffers[0], slab, sram];
    let buffers = [data[0], slab, sram, host.code_base];
    let launcher = || HostPinnedLauncher {
        inner: HostLauncher {
            buffers: &buffers,
            code_base: host.code_base,
            auth: host.auth,
        },
        buffers: Vec::new(),
        pinned_code: host.code_base,
        trace: Trace::default(),
    };
    let streams = [s.r_block_in, s.r_post_mixer, s.r_out];
    let sched = open_wide_moe_schedule(
        ExpertClass::Reading,
        cfg,
        s.work_base,
        None,
        rows,
        Some(sram),
        [true; 2],
        Some(v2),
        false,
    )
    .unwrap();
    let count = sched.program_count();
    let groups: Vec<_> = sched.prefill_groups(true).collect();
    assert_eq!(
        sched.prefill_groups(false).collect::<Vec<_>>(),
        (0..count).map(|i| i..i + 1).collect::<Vec<_>>()
    );
    assert!(groups.iter().cloned().flatten().eq(0..count));
    assert_eq!(groups, [0..count], "{what}");
    let mut tight = sched.clone();
    let sc = sched.v2.unwrap().1;
    let (mut before, mut after) = (Stats::default(), Stats::default());
    let (old, new) = (launcher(), launcher());
    tight.scratch = s
        .work_base
        .subspan(0, sc.chain_bytes().unwrap() - 1)
        .unwrap();
    assert!(tight
        .emit_prefill_chain(0..count, &new, cfg, &mw, streams)
        .is_err());
    tight.exec_class = crate::engine::nemochonk::experts::wide::MoeExecClass::Writing;
    assert_eq!(tight.prefill_groups(true).count(), count);

    let mut baseline = vec![];
    for i in 0..count {
        let nodes = sched
            .emit_program(i, &old, cfg, &mw, streams[0], streams[1], streams[2])
            .unwrap();
        let reuse = sched.reuse_spans(i);
        let wired = Dag::with_tiled_reuse(nodes, &data, reuse).unwrap();
        before.add(&wired, reuse, &old.trace.files.borrow());
        let base = baseline.len();
        baseline.extend(wired.into_iter().map(|n| (i, base, n)));
    }
    let reuse = sched.reuse_spans(0);
    let nodes = sched
        .emit_prefill_chain(0..count, &new, cfg, &mw, streams)
        .unwrap();
    let wired = Dag::with_tiled_reuse(nodes, &data, reuse)
        .unwrap_or_else(|e| panic!("{what} wiring: {e:?}"));
    assert_eq!(wired.len(), baseline.len());
    assert_eq!(old.trace.files, new.trace.files);
    let mut old_tpc = old.trace.views.into_inner().into_iter();
    let mut new_tpc = new.trace.views.into_inner().into_iter();
    let mut views = Vec::new();
    let h = sc.s_h.bind(s.work_base).unwrap();
    for (node, (chunk, base, prev)) in wired.iter().zip(baseline) {
        let mut expected = operands(&prev.op, &mut old_tpc);
        let actual = operands(&node.op, &mut new_tpc);
        let mut renamed = false;
        for view in &mut expected {
            if chunk > 0 && view.start >= h.address() && view.end <= h.address() + h.bytes() {
                let delta = sc.total_bytes - sc.s_h.offset + (chunk as u64 - 1) * h.bytes();
                view.start += delta;
                view.end += delta;
                renamed = true;
            }
        }
        assert_eq!(actual, expected);
        if !renamed {
            assert!(same(&node.op, &prev.op));
        }
        assert!(prev.after.iter().all(|p| node.after.contains(&(p + base))));
        views.push(actual);
    }
    assert!(old_tpc.next().is_none() && new_tpc.next().is_none());
    let issued = in_time_order(wired.clone()).unwrap();
    let order = permutation(&wired, &issued);
    check_history(&issued, &order, &views).unwrap_or_else(|e| panic!("{what}: {e}"));
    let priority = PrefillDagOrder::FeedMatrix.issue(wired.clone()).unwrap();
    let order = permutation(&wired, &priority);
    check_history(&priority, &order, &views).unwrap_or_else(|e| panic!("{what}: {e}"));
    after.add(&issued, reuse, &new.trace.files.borrow());
    assert_eq!((before.mme, before.tpc), (after.mme, after.tpc));
    assert!(after.pages * steps.len() < STOCK_SHARED_PAGES);
    eprintln!("CHAIN {what} plain={} wide={} runs={runs} scratch={} need={} slot={} groups={groups:?} before={before:?} after={after:?}",
        dags.len() - steps.len(), steps.len(), s.work_base.bytes(), sc.total_bytes, sc.s_h.bytes);
}

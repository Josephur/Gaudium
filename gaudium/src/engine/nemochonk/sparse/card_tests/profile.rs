//! What each launch reads and writes, and how long it takes.

use crate::engine::nemochonk::sparse::DsaStep;
use g2cf_exec::packets::dag::Operation;
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
use std::collections::BTreeMap;

fn op_hbm_bytes(op: &Operation) -> u64 {
    match op {
        Operation::Gemm(g) => g.matrix_spans().iter().map(|&(_, b)| b).sum(),
        Operation::Fp32(g) => g.matrix_spans().iter().map(|&(_, b)| b).sum(),
        Operation::DenseF32(g) => g.matrix_spans().iter().map(|&(_, b)| b).sum(),
        Operation::Edma(e) => e.bytes().saturating_mul(2),
        _ => 0,
    }
}

pub(super) fn dsa_step_label_and_bytes(step: &DsaStep) -> (String, u64) {
    match step {
        DsaStep::Product(op) => {
            let lbl = match op {
                Operation::Gemm(g) => {
                    let [m, k, n] = g.dimensions();
                    format!("mme_gemm({m}x{k}x{n},t={})", g.tile_count())
                }
                Operation::Fp32(g) => {
                    let [m, k, n] = g.dimensions();
                    format!("mme_f32({m}x{k}x{n},t={})", g.tile_count())
                }
                _ => "mme_other".to_string(),
            };
            (lbl, op_hbm_bytes(op))
        }
        DsaStep::Kernel(p, tensors, scalars) => {
            let bytes: u64 = tensors.iter().map(|t| t.buffer.bytes()).sum();
            let base = p.file.split("_gaudi2").next().unwrap_or(p.file);
            let lbl = if base == "dsa_idx_select" {
                let mode = scalars.get(4).copied().unwrap_or(9);
                format!("{base}(m{mode})")
            } else {
                base.to_string()
            };
            (lbl, bytes)
        }
    }
}

pub(super) fn gdp_step_label_and_bytes(step: &crate::engine::nemochonk::recurrent::GdpStep) -> (String, u64) {
    use crate::engine::nemochonk::recurrent::GdpStep;
    match step {
        GdpStep::Product(op) => {
            let lbl = match op {
                Operation::DenseF32(g) => {
                    let [m, k, n] = g.dimensions();
                    let ta = if g.transposes_a() { "T" } else { "" };
                    format!("mme_df32({}x{m}x{k}x{n}{ta})", g.count())
                }
                Operation::Gemm(g) => {
                    let [m, k, n] = g.dimensions();
                    format!("mme_gemm({m}x{k}x{n})")
                }
                _ => "mme_other".to_string(),
            };
            (lbl, op_hbm_bytes(op))
        }
        GdpStep::Kernel(p, tensors, _) => {
            let bytes: u64 = tensors.iter().map(|t| t.buffer.bytes()).sum();
            let base = p.file.split("_gaudi2").next().unwrap_or(p.file);
            (base.to_string(), bytes)
        }
    }
}

pub(super) fn profile_dag(
    session: &mut DagSession,
    tag: &str,
    rows: u32,
    algo_bytes: u64,
    step_info: &[(String, u64)],
    dag: &PreparedDag,
    dump_launches: bool,
) {
    // Warm up once before capturing PSOC 50 MHz hardware trace.
    session.run(dag).unwrap();
    let (split, mut trace_steps) = match crate::engine::direct_trace::capture(session, dag) {
        Ok(res) => res,
        Err(e) => {
            eprintln!("PROF {tag} | T={rows} | capture FAILED: {e}");
            return;
        }
    };
    let us = |ticks: u64| ticks as f64 / 50.0;
    let dev_us = us(split.span);
    let mme_us = us(split.mme);
    let tpc_us = us(split.tpc);
    let both_us = us(split.both);
    let union_us = us(split.mme + split.tpc - split.both);
    let idle_us = us(split.idle);

    // Measure streamed wall-clock time per DAG copy (adapting repeat count for slow DAGs).
    let (n_lo, n_hi, reps) = if dev_us < 1500.0 {
        (8usize, 40usize, 3usize)
    } else if dev_us < 15_000.0 {
        (2, 10, 3)
    } else {
        (1, 3, 2)
    };
    let run_n = |session: &mut DagSession, copies: usize| -> f64 {
        let dags = vec![dag; copies];
        (0..reps)
            .map(|_| {
                let t0 = std::time::Instant::now();
                session.run_sequence_streamed(&dags).unwrap();
                t0.elapsed().as_secs_f64() * 1e6
            })
            .fold(f64::MAX, f64::min)
    };
    let t_lo = run_n(session, n_lo);
    let t_hi = run_n(session, n_hi);
    let wall_us = (t_hi - t_lo) / ((n_hi - n_lo) as f64);
    let host_gap_us = wall_us - dev_us;

    let total_op_bytes: u64 = step_info.iter().map(|(_, b)| *b).sum();
    let op_gbs = if dev_us > 0.0 {
        (total_op_bytes as f64) / (dev_us * 1e-6) / 1e9
    } else {
        0.0
    };
    let algo_gbs = if dev_us > 0.0 {
        (algo_bytes as f64) / (dev_us * 1e-6) / 1e9
    } else {
        0.0
    };
    let per_tok_dev = dev_us / f64::from(rows);
    let per_tok_wall = wall_us / f64::from(rows);
    eprintln!(
        "PROF {tag} | T={rows} dispatches={} nodes={} | dev={dev_us:.1}us ({per_tok_dev:.2}us/tok) wall={wall_us:.1}us ({per_tok_wall:.2}us/tok) host_gap={host_gap_us:+.1}us | mme={mme_us:.1} tpc={tpc_us:.1} both={both_us:.1} union={union_us:.1} neither={idle_us:.1} ({:.1}%) | op_hbm={:.2}MiB ({op_gbs:.1}GB/s, {:.1}%) algo_hbm={:.2}MiB ({algo_gbs:.1}GB/s, {:.1}%)",
        trace_steps.len(),
        step_info.len(),
        if dev_us > 0.0 { 100.0 * idle_us / dev_us } else { 0.0 },
        total_op_bytes as f64 / (1024.0 * 1024.0),
        100.0 * op_gbs / 2450.0,
        algo_bytes as f64 / (1024.0 * 1024.0),
        100.0 * algo_gbs / 2450.0,
    );

    // Group dispatches by kind (count, sum window us, critical-path moved us, sum HBM MiB).
    trace_steps.sort_by_key(|s| (s.end, s.start));
    let mut by_kind: BTreeMap<String, (usize, u64, u64, u64)> = BTreeMap::new();
    let mut frontier = 0u64;
    for s in &trace_steps {
        let lbl = s
            .nodes
            .first()
            .and_then(|&idx| step_info.get(idx))
            .map(|(l, _)| l.as_str())
            .unwrap_or("?");
        let bytes: u64 = s
            .nodes
            .iter()
            .filter_map(|&idx| step_info.get(idx))
            .map(|(_, b)| *b)
            .sum();
        let key = format!("{} {}", s.engine, lbl);
        let e = by_kind.entry(key).or_default();
        e.0 += 1;
        e.1 += s.end.saturating_sub(s.start);
        e.2 += s.end.saturating_sub(frontier);
        e.3 += bytes;
        frontier = frontier.max(s.end);
    }
    let mut rows_k: Vec<_> = by_kind.into_iter().collect();
    rows_k.sort_by_key(|(_, (_, _, moved, _))| std::cmp::Reverse(*moved));
    for (k, (cnt, win, moved, bytes)) in rows_k {
        let win_us = us(win);
        let mov_us = us(moved);
        let gbs = if win_us > 0.0 {
            (bytes as f64) / (win_us * 1e-6) / 1e9
        } else {
            0.0
        };
        eprintln!(
            "  OP {k:<36} n={cnt:<4} moved={mov_us:8.1}us win={win_us:8.1}us hbm={:7.2}MiB ({gbs:6.1}GB/s)",
            bytes as f64 / (1024.0 * 1024.0),
        );
    }

    if dump_launches {
        trace_steps.sort_by_key(|s| (s.start, s.end));
        let mut prev_end = 0u64;
        for (i, s) in trace_steps.iter().enumerate() {
            let lbl = s
                .nodes
                .first()
                .and_then(|&idx| step_info.get(idx))
                .map(|(l, _)| l.as_str())
                .unwrap_or("?");
            let gap = if i == 0 {
                s.start as i64
            } else {
                s.start as i64 - prev_end as i64
            };
            eprintln!(
                "    L{i:03} {:<3} {:<30} [{:8.1}..{:8.1}] dur={:7.1}us gap={:+6.1}us nodes={:?}",
                s.engine,
                lbl,
                us(s.start),
                us(s.end),
                us(s.end.saturating_sub(s.start)),
                gap as f64 / 50.0,
                s.nodes,
            );
            prev_end = prev_end.max(s.end);
        }
    }
}

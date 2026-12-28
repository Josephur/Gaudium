//! Builds the programs that the tests run.

use crate::engine::nemochonk::sparse::{dsa_dag_predecessors, DsaStep, Pinned};
use g2cf_exec::arena::Span;
use g2cf_exec::kernel::Kernel as Object;
use g2cf_exec::packets::dag::{Node, Operation};
use g2cf_exec::runtime::dag::{DagSession, PreparedDag};
use g2cf_exec::tpc::{Authenticated, Cache};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Builds a `PreparedDag` from `DsaStep`s using `prepare_tiled_windows_reusing` (which supports
/// both repeated 32K MME walks and reused scratch spans on routed `DagCompactReports` firmware)
/// plus optional unchained concurrent MME stress ops.
pub(super) fn build_dsa_dag(
    session: &mut DagSession,
    dir: &Path,
    steps: &[DsaStep],
    concurrent_mme: &[Operation],
    reuse: &[Span],
    chained: bool,
) -> PreparedDag {
    let files: BTreeMap<&str, (Pinned, Vec<u8>)> = steps
        .iter()
        .filter_map(|s| match s {
            DsaStep::Kernel(p, ..) => {
                Some((p.file, (*p, std::fs::read(dir.join(p.file)).unwrap())))
            }
            DsaStep::Product(_) => None,
        })
        .collect();
    let texts: BTreeMap<&str, Authenticated<'_>> = files
        .iter()
        .map(|(&file, (p, bytes))| {
            let auth = p
                .spec
                .authenticate(Object::elf(bytes, ".text").unwrap())
                .unwrap_or_else(|e| panic!("authenticate {file}: {e}"));
            (file, auth)
        })
        .collect();
    let staged: BTreeMap<&str, _> = texts
        .iter()
        .map(|(&file, k)| (file, session.stage_kernel(k).unwrap()))
        .collect();
    let mut reuse_vec: Vec<Span> = reuse.to_vec();
    let mut seen = BTreeSet::new();
    reuse_vec.retain(|s| seen.insert((s.address(), s.bytes())));

    session
        .prepare_tiled_windows_reusing(&reuse_vec, |b| {
            let mut nodes = Vec::with_capacity(steps.len() + concurrent_mme.len());
            for (i, step) in steps.iter().enumerate() {
                let op = match step {
                    DsaStep::Product(op) => op.clone(),
                    DsaStep::Kernel(p, tensors, scalars) => Operation::Tpc(b.tpc_launch(
                        staged[p.file],
                        &texts[p.file],
                        tensors,
                        scalars,
                        p.space,
                        Cache::Prefetch,
                    )?),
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
            for op in concurrent_mme {
                nodes.push(Node {
                    op: op.clone(),
                    after: vec![],
                });
            }
            b.with_tiled_reuse(nodes, &reuse_vec)
        })
        .unwrap()
}

pub(super) fn build_dsa_dag_fallible(
    session: &mut DagSession,
    dir: &Path,
    steps: &[DsaStep],
    reuse: &[Span],
    chained: bool,
) -> std::result::Result<PreparedDag, String> {
    let files: BTreeMap<&str, (Pinned, Vec<u8>)> = steps
        .iter()
        .filter_map(|s| match s {
            DsaStep::Kernel(p, ..) => {
                Some((p.file, (*p, std::fs::read(dir.join(p.file)).unwrap())))
            }
            DsaStep::Product(_) => None,
        })
        .collect();
    let texts: BTreeMap<&str, Authenticated<'_>> = files
        .iter()
        .map(|(&file, (p, bytes))| {
            let auth = p
                .spec
                .authenticate(Object::elf(bytes, ".text").unwrap())
                .unwrap_or_else(|e| panic!("authenticate {file}: {e}"));
            (file, auth)
        })
        .collect();
    let staged: BTreeMap<&str, _> = texts
        .iter()
        .map(|(&file, k)| (file, session.stage_kernel(k).unwrap()))
        .collect();
    let mut reuse_vec: Vec<Span> = reuse.to_vec();
    let mut seen = BTreeSet::new();
    reuse_vec.retain(|s| seen.insert((s.address(), s.bytes())));

    session
        .prepare_tiled_windows_reusing(&reuse_vec, |b| {
            let mut nodes = Vec::with_capacity(steps.len());
            for (i, step) in steps.iter().enumerate() {
                let op = match step {
                    DsaStep::Product(op) => op.clone(),
                    DsaStep::Kernel(p, tensors, scalars) => Operation::Tpc(b.tpc_launch(
                        staged[p.file],
                        &texts[p.file],
                        tensors,
                        scalars,
                        p.space,
                        Cache::Prefetch,
                    )?),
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
            b.with_tiled_reuse(nodes, &reuse_vec)
        })
        .map_err(|e| format!("{e}"))
}

pub(super) fn build_gdp_dag_fallible(
    session: &mut DagSession,
    dir: &Path,
    steps: &[crate::engine::nemochonk::recurrent::GdpStep],
    reuse: &[Span],
    chained: bool,
) -> std::result::Result<PreparedDag, String> {
    use crate::engine::nemochonk::recurrent::GdpStep;
    let files: BTreeMap<&str, (Pinned, Vec<u8>)> = steps
        .iter()
        .filter_map(|s| match s {
            GdpStep::Kernel(p, ..) => {
                Some((p.file, (*p, std::fs::read(dir.join(p.file)).unwrap())))
            }
            GdpStep::Product(_) => None,
        })
        .collect();
    let texts: BTreeMap<&str, Authenticated<'_>> = files
        .iter()
        .map(|(&file, (p, bytes))| {
            let auth = p
                .spec
                .authenticate(Object::elf(bytes, ".text").unwrap())
                .unwrap_or_else(|e| panic!("authenticate {file}: {e}"));
            (file, auth)
        })
        .collect();
    let staged: BTreeMap<&str, _> = texts
        .iter()
        .map(|(&file, k)| (file, session.stage_kernel(k).unwrap()))
        .collect();
    let mut reuse_vec: Vec<Span> = reuse.to_vec();
    let mut seen = BTreeSet::new();
    reuse_vec.retain(|s| seen.insert((s.address(), s.bytes())));

    session
        .prepare_tiled_windows_reusing(&reuse_vec, |b| {
            let mut nodes = Vec::with_capacity(steps.len());
            for (i, step) in steps.iter().enumerate() {
                let op = match step {
                    GdpStep::Product(op) => op.clone(),
                    GdpStep::Kernel(p, tensors, scalars) => Operation::Tpc(b.tpc_launch(
                        staged[p.file],
                        &texts[p.file],
                        tensors,
                        scalars,
                        p.space,
                        Cache::Prefetch,
                    )?),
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
            b.with_tiled_reuse(nodes, &reuse_vec)
        })
        .map_err(|e| format!("{e}"))
}

pub(super) fn build_dsa_dag_dataflow(
    session: &mut DagSession,
    dir: &Path,
    steps: &[DsaStep],
    reuse: &[Span],
) -> std::result::Result<PreparedDag, String> {
    let preds = dsa_dag_predecessors(steps, &[]).map_err(|e| format!("{e}"))?;
    let files: BTreeMap<&str, (Pinned, Vec<u8>)> = steps
        .iter()
        .filter_map(|s| match s {
            DsaStep::Kernel(p, ..) => {
                Some((p.file, (*p, std::fs::read(dir.join(p.file)).unwrap())))
            }
            DsaStep::Product(_) => None,
        })
        .collect();
    let texts: BTreeMap<&str, Authenticated<'_>> = files
        .iter()
        .map(|(&file, (p, bytes))| {
            let auth = p
                .spec
                .authenticate(Object::elf(bytes, ".text").unwrap())
                .unwrap_or_else(|e| panic!("authenticate {file}: {e}"));
            (file, auth)
        })
        .collect();
    let staged: BTreeMap<&str, _> = texts
        .iter()
        .map(|(&file, k)| (file, session.stage_kernel(k).unwrap()))
        .collect();
    let mut reuse_vec: Vec<Span> = reuse.to_vec();
    let mut seen = BTreeSet::new();
    reuse_vec.retain(|s| seen.insert((s.address(), s.bytes())));

    session
        .prepare_tiled_windows_reusing(&reuse_vec, |b| {
            let mut nodes = Vec::with_capacity(steps.len());
            for (i, step) in steps.iter().enumerate() {
                let op = match step {
                    DsaStep::Product(op) => op.clone(),
                    DsaStep::Kernel(p, tensors, scalars) => Operation::Tpc(b.tpc_launch(
                        staged[p.file],
                        &texts[p.file],
                        tensors,
                        scalars,
                        p.space,
                        Cache::Prefetch,
                    )?),
                };
                nodes.push(Node {
                    op,
                    after: preds[i].clone(),
                });
            }
            b.with_tiled_reuse(nodes, &reuse_vec)
        })
        .map_err(|e| format!("{e}"))
}

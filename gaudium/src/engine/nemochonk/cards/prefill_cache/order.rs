//! Which programs of a prompt tile are planned together ([`super::PrefillOptions`] orders the steps).
use super::layout::{PlannedPrefillDag, PrefillDagKind};
use crate::engine::direct_schedule::in_time_order;
use crate::engine::nemochonk::cards::dag_sched::{Priority, Schedule};
use g2cf_exec::packets::dag::Node;

pub(super) const DAG_ORDER_ENV: &str = "GAUDIUM_NEMO_PREFILL_DAG_ORDER";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PrefillDagOrder {
    #[default]
    Listed,
    Time,
    FeedMatrix,
    PolishShortCover,
    Gentle,
    ChainPolish,
    FeedPolish,
}

impl PrefillDagOrder {
    pub(super) fn with_schedule(self, schedule: Schedule) -> Self {
        match schedule {
            Schedule::ChainTime | Schedule::ChainPolishBurst => Self::Time,
            Schedule::ChainedPriority | Schedule::FeedPolishBurst => Self::FeedMatrix,
            Schedule::PolishShortCover => Self::PolishShortCover,
            Schedule::PolishV2Gentle => Self::Gentle,
            Schedule::ChainPolishV2 | Schedule::ChainTicketLocal
            | Schedule::ChainV2Burst | Schedule::ChainSiblings => Self::ChainPolish,
            Schedule::FeedPolishV2 | Schedule::FeedTicketLocal => Self::FeedPolish,
            _ => self,
        }
    }

    // TODO(rusty-bends-overhaul): only an absent value or the two exact spellings admit a stage.
    pub(super) fn parse(value: Option<&str>) -> Result<Self, String> {
        match value {
            None | Some("listed") => Ok(Self::Listed),
            Some("time") => Ok(Self::Time),
            Some(v) => Err(format!("{DAG_ORDER_ENV} is listed or time, not {v:?}")),
        }
    }

    /// Keep the recording order intact. The first SRAM panel reads the index prep outputs
    /// and uses separate scratch from QKV. Binding the combined list infers those RAW edges.
    /// Subsequent panels reuse the same banks and retain their drains.
    // TODO(rusty-bends-overhaul): join only the first scan to its prep, preserving all local edges and reuse spans.
    pub(super) fn group(self, dags: &mut Vec<PlannedPrefillDag>) -> Result<(), String> {
        if matches!(self, Self::Listed | Self::PolishShortCover | Self::Gentle) {
            return Ok(());
        }
        for dag in dags.iter_mut() {
            if let PrefillDagKind::SplitLoop(l) = &mut dag.kind {
                self.group(&mut l.body)?;
            }
        }
        let mut grouped: Vec<PlannedPrefillDag> = Vec::with_capacity(dags.len());
        for mut dag in dags.drain(..) {
            if dag.first_sram_panel {
                let prep = grouped
                    .last_mut()
                    .filter(|p| {
                        matches!((&p.kind, &dag.kind), (PrefillDagKind::Compute, PrefillDagKind::Compute))
                    })
                    .ok_or("missing prefill index prep before SRAM scan")?;
                let base = prep.nodes.len();
                for (i, node) in dag.nodes.iter_mut().enumerate() {
                    for parent in &mut node.after {
                        if *parent >= i {
                            return Err("invalid SRAM panel predecessor".into());
                        }
                        *parent += base;
                    }
                }
                prep.nodes.append(&mut dag.nodes);
                prep.reuse.append(&mut dag.reuse);
            } else {
                grouped.push(dag);
            }
        }
        *dags = grouped;
        Ok(())
    }

    /// `None` leaves the expert programs in the order of their setting.
    pub(in crate::engine::nemochonk::cards) fn expert_priority(self) -> Option<Priority> {
        match self {
            Self::FeedMatrix => Some(Priority::FeedMatrix),
            Self::Gentle => Some(Priority::GentlePrefill),
            Self::ChainPolish => Some(Priority::ChainPolish),
            Self::FeedPolish => Some(Priority::FeedPolish),
            Self::PolishShortCover => Some(Priority::PolishShortCover),
            Self::Listed | Self::Time => None,
        }
    }

    /// Called only after replaying the recorded TPC descriptors and wiring tiled reuse.
    // TODO(rusty-bends-overhaul): issue each bound operation once, behind every explicit and inferred predecessor.
    pub(super) fn issue(self, wired: Vec<Node>) -> Result<Vec<Node>, String> {
        match self {
            Self::Listed => Ok(wired),
            Self::Gentle => Priority::GentlePrefill.issue(wired),
            Self::ChainPolish => Priority::ChainPolish.issue(in_time_order(wired)?),
            Self::FeedPolish => Priority::FeedPolish.issue(in_time_order(wired)?),
            Self::Time => in_time_order(wired),
            Self::PolishShortCover => Priority::PolishShortCover.issue(wired),
            Self::FeedMatrix => Priority::FeedMatrix.issue(in_time_order(wired)?),
        }
    }
}

#[test]
fn each_schedule_has_its_prompt_order() {
    use PrefillDagOrder::*;
    for base in [Listed, Time] {
        assert_eq!(base.with_schedule(Schedule::Default), base);
        assert_eq!(base.with_schedule(Schedule::PolishV2Gentle), Gentle);
        assert_eq!(base.with_schedule(Schedule::ChainPolishV2), ChainPolish);
        assert_eq!(base.with_schedule(Schedule::FeedPolishV2), FeedPolish);
        assert_eq!(base.with_schedule(Schedule::ChainTicketLocal), ChainPolish);
        assert_eq!(base.with_schedule(Schedule::ChainV2Burst), ChainPolish);
        assert_eq!(base.with_schedule(Schedule::ChainSiblings), ChainPolish);
        assert_eq!(base.with_schedule(Schedule::FeedTicketLocal), FeedPolish);
        assert_eq!(base.with_schedule(Schedule::LargeGemmFirst), base);
        assert_eq!(base.with_schedule(Schedule::ChainTime), Time);
        assert_eq!(base.with_schedule(Schedule::PolishBurst), base);
        assert_eq!(base.with_schedule(Schedule::ChainPolishBurst), Time);
        assert_eq!(base.with_schedule(Schedule::ChainedPriority), FeedMatrix);
        assert_eq!(base.with_schedule(Schedule::FeedPolishBurst), FeedMatrix);
        assert_eq!(base.with_schedule(Schedule::PolishShortCover), PolishShortCover);
    }
}

#[test]
fn first_panel_requires_an_adjacent_compute_dag_and_local_parents() {
    use crate::engine::nemochonk::cards::decode_cache::dummy_launch;
    use g2cf_exec::packets::dag::{Node, Operation};
    let part = |kind, first_sram_panel, after| {
        let nodes = vec![Node { op: Operation::Tpc(dummy_launch().unwrap()), after }];
        PlannedPrefillDag { first_sram_panel, ..PlannedPrefillDag::of(kind, nodes, vec![]) }
    };
    let panel = || part(PrefillDagKind::Compute, true, vec![]);
    let prep = || part(PrefillDagKind::Compute, false, vec![]);
    let time = PrefillDagOrder::Time;
    assert!(time.group(&mut vec![panel()]).is_err());
    assert!(time
        .group(&mut vec![
            prep(),
            part(PrefillDagKind::Edma, false, vec![]),
            panel()
        ])
        .is_err());
    assert!(time
        .group(&mut vec![
            prep(),
            part(PrefillDagKind::Compute, true, vec![0])
        ])
        .is_err());
    let mut pair = vec![prep(), panel()];
    PrefillDagOrder::Listed.group(&mut pair).unwrap();
    assert_eq!(pair.len(), 2);
    time.group(&mut pair).unwrap();
    assert_eq!((pair.len(), pair[0].nodes.len()), (1, 2));
}

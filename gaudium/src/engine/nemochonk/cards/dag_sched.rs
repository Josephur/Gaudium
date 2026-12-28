//! Stage-local Direct V2 issue policies. Only fully wired graphs enter the reorderer.
use super::decode_stage_join::StageOrder;
use g2cf_exec::packets::dag::{Node, Operation};
use std::ffi::OsStr;

pub(super) const ENV: &str = "GAUDIUM_NEMO_DAG_SCHED";

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(super) enum Schedule {
    Default,
    LargeGemmFirst,
    ChainTime,
    ChainedPriority,
    PolishBurst,
    ChainPolishBurst,
    FeedPolishBurst,
    PolishShortCover,
    PolishV2Gentle,
    ChainPolishV2,
    FeedPolishV2,
    ChainTicketLocal,
    FeedTicketLocal,
    ChainV2Burst,
    ChainSiblings,
}

impl Schedule {
    // TODO(rusty-bends-overhaul): malformed settings never select a different execution path.
    pub(super) fn parse(value: Option<&OsStr>) -> Result<Self, String> {
        match value {
            None => Ok(Self::Default),
            Some(s) if s == "default" => Ok(Self::Default),
            Some(s) if s == "large-gemm-first" => Ok(Self::LargeGemmFirst),
            Some(s) if s == "chain-time" => Ok(Self::ChainTime),
            Some(s) if s == "chained-priority" => Ok(Self::ChainedPriority),
            Some(s) if s == "polish-burst" => Ok(Self::PolishBurst),
            Some(s) if s == "chain-polish-burst" => Ok(Self::ChainPolishBurst),
            Some(s) if s == "feed-polish-burst" => Ok(Self::FeedPolishBurst),
            Some(s) if s == "polish-short-cover" => Ok(Self::PolishShortCover),
            Some(s) if s == "polish-v2-gentle" => Ok(Self::PolishV2Gentle),
            Some(s) if s == "chain-polish-v2" => Ok(Self::ChainPolishV2),
            Some(s) if s == "feed-polish-v2" => Ok(Self::FeedPolishV2),
            Some(s) if s == "chain-ticket-local" => Ok(Self::ChainTicketLocal),
            Some(s) if s == "feed-ticket-local" => Ok(Self::FeedTicketLocal),
            Some(s) if s == "chain-v2-burst" => Ok(Self::ChainV2Burst),
            Some(s) if s == "chain-siblings" => Ok(Self::ChainSiblings),
            other => Err(format!("{ENV} must be default, large-gemm-first, chain-time, chained-priority, polish-burst, chain-polish-burst, feed-polish-burst, polish-short-cover, polish-v2-gentle, chain-polish-v2, feed-polish-v2, chain-ticket-local, feed-ticket-local, chain-v2-burst or chain-siblings, got {other:?}")),
        }
    }

    pub(super) fn from_env() -> Result<Self, String> {
        Self::parse(std::env::var_os(ENV).as_deref())
    }

    /// Apply the measured cached writing schedule only to stages with the same arithmetic.
    /// Chaining is optional and must fit the arena admitted by placement.
    // TODO(rusty-bends-overhaul): the default never chains without an admitted workspace or replaces a requested schedule.
    pub(super) fn automatic(
        spec: &crate::engine::nemochonk::spec::NemoChonkSpec,
        arena: &super::stage_loader::StageArenaPlan,
        enabled: bool,
        allow_chain: bool,
    ) -> Self {
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::engine::nemochonk::spec::KvCacheFormat;
        if !enabled || arena.formats.precision() != Some(WeightPrecision::HybridMoeFp8)
            || arena.lane_state.kv_format != KvCacheFormat::Bf16
        {
            return Self::Default;
        }
        if allow_chain {
            match super::placement::check_chain_scratch(spec, arena) {
                Ok(()) => return Self::ChainPolishBurst,
                Err(reason) => eprintln!("[nemochonk] keeping separate prefill chunks to retain the requested context ({reason})"),
            }
        }
        Self::PolishBurst
    }

    pub(super) fn chains(self) -> bool {
        matches!(
            self,
            Self::ChainTime
                | Self::ChainedPriority
                | Self::ChainPolishBurst
                | Self::FeedPolishBurst
                | Self::ChainPolishV2
                | Self::FeedPolishV2
                | Self::ChainTicketLocal
                | Self::FeedTicketLocal
                | Self::ChainV2Burst
                | Self::ChainSiblings
        )
    }

    pub(super) fn validate(self, v2: bool, chain: bool) -> Result<(), String> {
        if self == Self::Default {
            return Ok(());
        }
        let bypass = std::env::var("GAUDIUM_NEMO_NO_DECODE_CACHE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        self.check(v2, bypass, chain)
    }

    // TODO(rusty-bends-overhaul): each enabled preset requires the cached V2 writing path.
    fn check(self, v2: bool, bypass: bool, chain: bool) -> Result<(), String> {
        if !v2 || bypass {
            return Err(format!("{ENV} requires V2 experts and the decode cache"));
        }
        if self.chains() && !chain {
            return Err(format!(
                "{ENV} chained modes require GAUDIUM_NEMO_PREFILL_CHAIN=1 for scratch"
            ));
        }
        Ok(())
    }

    pub(super) fn decode(self, base: StageOrder) -> StageOrder {
        match self {
            Self::Default => base,
            Self::ChainTicketLocal | Self::FeedTicketLocal => StageOrder::PolishV2TicketLocal,
            Self::ChainV2Burst => StageOrder::PolishV2Burst,
            Self::ChainSiblings => StageOrder::PolishV2Siblings,
            Self::PolishV2Gentle | Self::ChainPolishV2 | Self::FeedPolishV2 => {
                StageOrder::PolishV2Gentle
            }
            Self::LargeGemmFirst if matches!(base, StageOrder::Listed | StageOrder::Large) => StageOrder::LargeGemm,
            Self::ChainTime => StageOrder::Time,
            Self::PolishShortCover => StageOrder::PolishShortCover,
            Self::PolishBurst | Self::ChainPolishBurst | Self::FeedPolishBurst => {
                StageOrder::PolishBurst
            }
            Self::LargeGemmFirst | Self::ChainedPriority => StageOrder::TimeLargeGemm,
        }
    }
}

mod ready;
pub(super) use ready::Priority;
use ready::Work;

impl Priority {
    pub(super) fn issue(self, nodes: Vec<Node>) -> Result<Vec<Node>, String> {
        let mut work = Vec::with_capacity(nodes.len());
        for n in &nodes {
            let bytes = match &n.op {
                Operation::Gemm(g) => Some(g.matrix_spans()[1].1),
                Operation::Fp32(g) => Some(g.matrix_spans()[1].1),
                Operation::DenseF32(g) => Some(g.matrix_spans()[1].1),
                Operation::Tpc(_) => None,
                _ => return Err(format!("{ENV}: expected a wired matrix/TPC program")),
            };
            work.push(Work::new(bytes, &n.after));
        }
        let order = self.order(&mut work)?;
        remap(nodes, &order)
    }
}

// TODO(rusty-bends-overhaul): every source is issued once and every edge still points to its original producer.
fn remap(nodes: Vec<Node>, order: &[usize]) -> Result<Vec<Node>, String> {
    if order.len() != nodes.len() {
        return Err(format!("{ENV}: incomplete issue order"));
    }
    let mut at = vec![usize::MAX; nodes.len()];
    let mut src: Vec<_> = nodes.into_iter().map(Some).collect();
    let mut out = Vec::with_capacity(order.len());
    for &i in order {
        let mut n = src
            .get_mut(i)
            .and_then(Option::take)
            .ok_or("invalid scheduler permutation")?;
        for p in &mut n.after {
            *p = *at
                .get(*p)
                .filter(|&&t| t < out.len())
                .ok_or("scheduler lost a predecessor")?;
        }
        at[i] = out.len();
        out.push(n);
    }
    Ok(out)
}

#[cfg(test)]
mod tests;

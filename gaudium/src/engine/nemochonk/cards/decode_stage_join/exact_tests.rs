//! Whole stages with their exact experts inside.

use super::exact::require_bf16_join;
use crate::engine::nemochonk::cards::stage_loader::StageFormats;
use super::tests::{HostPinnedLauncher, STOCK_COMPLETION_DEPTH, STOCK_SHARED_PAGES};
use super::*;
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{PinnedLauncher, StageDecodeUnit};
use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, K};
use crate::engine::nemochonk::experts::moe::MoeBlockConfig;
use crate::engine::nemochonk::experts::wide::{joined_bf16_plan, JoinedWords, JOINED_BF16_MAX_ROWS};
use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
use crate::engine::nemochonk::spec::NemoChonkSpec;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Dag, Operation},
    tpc::{IndexSpace, Launch, Tensor},
};
use std::cell::RefCell;

/// Notes every launch: the kernel, its sizes and numbers, and where it reads or writes outside the
/// scratch memory, whose addresses differ from one way of joining to the other.
pub(super) struct Noting<'a> {
    host: &'a HostPinnedLauncher<'a>,
    scratch: Span,
    seen: RefCell<Vec<String>>,
}

impl<'a> Noting<'a> {
    pub(super) fn new(host: &'a HostPinnedLauncher<'a>, scratch: Span) -> Self {
        Self { host, scratch, seen: RefCell::default() }
    }

    pub(super) fn taken(self) -> Vec<String> {
        self.seen.into_inner()
    }

    fn place(&self, s: Span) -> Option<Span> {
        (!self.scratch.contains(s)).then_some(s)
    }
}

impl KernelLauncher for Noting<'_> {
    fn launch(&self, k: K, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Launch, String> {
        let at: Vec<_> = views.iter().map(|&(s, dims)| (self.place(s), dims)).collect();
        self.seen.borrow_mut().push(format!("{} {at:?} {scalars:?}", k as usize));
        self.host.launch(k, views, scalars, space)
    }
}

impl PinnedLauncher for Noting<'_> {
    fn launch_pinned(&self, p: &Pinned, tensors: &[Tensor], scalars: &[u32]) -> Result<Launch, String> {
        self.seen.borrow_mut().push(format!("{} {} {scalars:?}", p.file, tensors.len()));
        self.host.launch_pinned(p, tensors, scalars)
    }
}

/// `joined` is one program for the whole stage. It holds every launch of the split stage, in its
/// order and with its sizes, and besides them only the launches of the experts. Gives its nodes and
/// command pages.
pub(super) fn check_joined_stage(
    what: &str,
    [split, joined]: [(&PlannedUnifiedWriting, Vec<String>); 2],
    cfgs: &std::collections::BTreeMap<usize, MoeBlockConfig>,
    data: &[Span],
    rows: u32,
) -> [usize; 2] {
    let ((split, split_seen), (plan, seen)) = (split, joined);
    let [StageDecodeUnit::Plain(group)] = plan.units.as_slice() else {
        panic!("{what}: {} programs", plan.units.len());
    };
    assert!(plan.head_chunks.is_empty() && split.expert_words.is_none());
    let wide = split.units.iter().filter(|u| matches!(u, StageDecodeUnit::WideMoe { .. })).count();
    assert_eq!(wide, cfgs.len(), "{what}");

    let mut rest = seen.iter();
    for launch in &split_seen {
        assert!(rest.any(|l| l == launch), "{what}: lost or moved {launch}");
    }
    let waves = joined_bf16_plan(cfgs.values().next().unwrap(), rows).unwrap();
    // Read, router, plan, gather, activation, sum, two norms, activation of the shared part, write.
    let per_block = 10 + waves.total_trains() as usize;
    assert_eq!(seen.len() - split_seen.len(), cfgs.len() * per_block, "{what}");

    assert!(group.nodes.iter().all(|n| {
        matches!(n.op, Operation::Tpc(_) | Operation::Gemm(_) | Operation::Fp32(_) | Operation::DenseF32(_))
    }), "{what}: a routed product or a copy");
    let wired = Dag::with_tiled_reuse(group.nodes.clone(), data, &group.reuse).unwrap_or_else(|e| panic!("{what}: {e:?}"));
    let pages = Dag::tiled_window_pages(&wired, &group.reuse, STOCK_COMPLETION_DEPTH).unwrap_or_else(|e| panic!("{what}: {e:?}"));
    assert!(wired.len() <= MAX_JOINED_STAGE_NODES && pages < STOCK_SHARED_PAGES / 8, "{what}: {} nodes {pages} pages", wired.len());

    // The words of every block outlive the step: each is written once, and no other step touches them.
    let words = plan.expert_words.expect("the host checks the words of joined experts");
    assert_eq!((words.plan, words.blocks as usize), (waves, cfgs.len()));
    assert_eq!(words.span.bytes(), JoinedWords::bytes(&waves, words.blocks));
    assert!(group.reuse.iter().all(|r| !r.overlaps(words.span)), "{what}: words in memory that is written again");
    [wired.len(), pages]
}

#[test]
fn explicit_join_refuses_unknown_values_and_v2_experts() {
    let parse_bf16_join = |value, v2_experts| StageFormats { v2_experts, ..StageFormats::BF16 }.bf16_join(value, false, false);
    for v2 in [false, true] {
        assert_eq!(parse_bf16_join(None, v2), Ok(false));
        assert_eq!(parse_bf16_join(Some("0"), v2), Ok(false));
        for bad in ["", "2", "true", "1 ", "on"] {
            assert!(parse_bf16_join(Some(bad), v2).is_err(), "{bad:?}");
        }
    }
    assert_eq!(parse_bf16_join(Some("1"), false), Ok(true));
    assert!(parse_bf16_join(Some("1"), true).is_err());
}

#[test]
fn both_models_can_join_and_mixed_experts_are_refused_before_the_card_opens() {
    let cfgs = |spec: &NemoChonkSpec| -> Vec<MoeBlockConfig> {
        spec.blocks.iter().filter(|b| b.kind.has_moe()).map(|b| MoeBlockConfig::from_block(spec, b).unwrap()).collect()
    };
    let (flash, nano) = (cfgs(&flash_spec_for_tests()), cfgs(&nano_spec_for_tests()));
    for all in [&flash, &nano] {
        assert!(!all.is_empty());
        require_bf16_join(0, all.iter()).unwrap();
    }
    require_bf16_join(0, [].iter()).unwrap();
    assert!(require_bf16_join(0, flash.iter().chain(&nano)).is_err());
    let mut odd = flash;
    odd[1].expert_hidden_dim /= 2;
    assert!(require_bf16_join(0, odd.iter()).is_err());
    assert_eq!(JOINED_BF16_MAX_ROWS, 8);
}

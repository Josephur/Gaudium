//! Plan the full reading tile of every lane at each context length a load prepares at its start.
//! Check which prepared programs one tile may take from another: within a lane all that are equal,
//! across lanes only those that hold no user's state.
use super::super::{
    order::PrefillDagOrder,
    record::{fingerprint, launches_in, touches, Recorder},
};
use super::*;

#[test]
fn a_lane_builds_only_its_sparse_mixers_again_for_another_context_length() {
    check_stage("Nano", nano_spec_for_tests(), 1, 32_768, 0, false, true, Check::Shares);
    for rank in 0..4 {
        check_stage("Flash", flash_spec_for_tests(), 4, 32_768, rank, true, true, Check::Shares);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check(
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    base: Span,
    sram: Span,
    gdp: GdpGeometry,
    dsa: DsaGeometry,
    dense: &BTreeMap<usize, DenseFfnConfig>,
    moe: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index: &BTreeMap<usize, usize>,
    sparse_index: &BTreeMap<usize, usize>,
) {
    let state = arena.state_arena.bind(base).unwrap();
    let lanes: Vec<_> = (0..arena.lanes).map(|i| arena.lane_state.lane_span(state, i as u32).unwrap()).collect();
    assert_eq!(lanes.len(), 3);
    let lengths = [2_048u32, 8_192, 32_768];
    for order in [PrefillDagOrder::Listed, PrefillDagOrder::ChainPolish] {
        // Key of every program that is not built for one context length alone: its lane and whether
        // it holds state.
        let mut seen: BTreeMap<u128, (usize, bool)> = BTreeMap::new();
        for (lane, &span) in lanes.iter().enumerate() {
            let bound = arena.lane_state.bind_lane(span).unwrap();
            let mut own = std::collections::BTreeSet::new();
            let mut steps = Vec::new();
            for ctx_bucket in lengths {
                let key = PrefillProgramKey {
                    full_only: false,
                    lane,
                    sub_rows: 1024,
                    border_row_offset: 0,
                    ctx_bucket,
                    state_parity: 0,
                    conv_slot_in: 0,
                    want_all_hidden: arena.mtp.is_some(),
                    want_last_row_head: arena.head.is_some(),
                    expert_class: ExpertClass::Reading,
                };
                let options = PrefillOptions { dag_order: order, ..Default::default() };
                let rec = Recorder::new().unwrap();
                let mut plan = plan_cached_stage_prefill(
                    &rec, spec, arena, base, Some(sram), &bound, gdp, dsa, dense, moe, gdp_index, sparse_index, key,
                    true, options, |_| Ok(()),
                )
                .unwrap();
                order.group(&mut plan.dags).unwrap();
                let launches = rec.into_launches();
                let mut rest = launches.as_slice();
                let (mut all, mut built) = (0usize, 0usize);
                for dag in &plan.dags {
                    let (calls, next) = rest.split_at(launches_in(&dag.nodes));
                    rest = next;
                    all += dag.nodes.len();
                    let id = fingerprint(&dag.nodes, &dag.reuse, calls);
                    if dag.ctx_dependent || id == 0 {
                        built += dag.nodes.len();
                        continue;
                    }
                    // The state of all users, as the builder holds it.
                    let holds = touches(&dag.nodes, &dag.reuse, calls, &[state, span]);
                    let user = lanes.iter().position(|&l| touches(&dag.nodes, &dag.reuse, calls, &[l]));
                    assert!(user.is_none_or(|u| u == lane), "stage {} lane {lane} reaches lane {user:?}", arena.rank);
                    assert!(user.is_none() || holds);
                    match seen.get(&id) {
                        // Another user's program under the same key: it must be free for all.
                        Some(&(other, held)) => {
                            assert_eq!(held, holds, "one key, two answers");
                            assert!(other == lane || !holds, "stage {} lane {lane} would run a program of lane {other}", arena.rank);
                        }
                        None => {
                            seen.insert(id, (lane, holds));
                        }
                    }
                    if own.insert(id) {
                        built += dag.nodes.len();
                    }
                }
                assert!(rest.is_empty());
                steps.push((all, built));
            }
            eprintln!("  [share_steps] stage {} {order:?} lane {lane}: (all, built) per length {steps:?}", arena.rank);
            // The first length builds everything; a later one its index scans and what of the
            // sparse mixers depends on the number of keys (320 and 576 of 26,920 steps on Nano).
            assert_eq!(steps[0].0, steps[0].1);
            for &(all, built) in &steps[1..] {
                assert!(built > 0 && built * 20 <= all, "stage {} lane {lane}: {built} of {all} steps built again", arena.rank);
            }
        }
    }
}

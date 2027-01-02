//! Every step of the real prompt plans keeps its role through grouping, launch replay and issue order.
use super::super::{
    order::PrefillDagOrder,
    record::{launches_in, Recorder},
    roles::{planned, Listed, Role},
};
use super::*;

#[test]
fn the_mixers_of_nano_and_flash_keep_their_roles_in_every_order() {
    check_stage("Nano", nano_spec_for_tests(), 1, 32_768, 0, false, true, Check::Roles);
    check_stage("Flash", flash_spec_for_tests(), 4, 32_768, 2, false, true, Check::Roles);
}

#[allow(clippy::too_many_arguments)]
pub(super) fn check(
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    base: Span,
    sram: Span,
    host: &HostPinnedLauncher<'_>,
    lane: &crate::engine::nemochonk::state::BoundLaneState,
    gdp: GdpGeometry,
    dsa: DsaGeometry,
    dense: &BTreeMap<usize, DenseFfnConfig>,
    moe: &BTreeMap<usize, MoeBlockConfig>,
    gdp_index: &BTreeMap<usize, usize>,
    sparse_index: &BTreeMap<usize, usize>,
) {
    for order in [PrefillDagOrder::Listed, PrefillDagOrder::Time, PrefillDagOrder::ChainPolish] {
        for ctx_bucket in [8_192u32, 32_768, 131_072] {
            let key = PrefillProgramKey {
                full_only: false, lane: 0, sub_rows: 1024, border_row_offset: 0, ctx_bucket, state_parity: 0,
                conv_slot_in: 0, want_all_hidden: false, want_last_row_head: arena.head.is_some(),
                expert_class: ExpertClass::Reading,
            };
            let options = PrefillOptions { dag_order: order, ..Default::default() };
            let rec = Recorder::new().unwrap();
            let mut plan = plan_cached_stage_prefill(
                &rec, spec, arena, base, Some(sram), lane, gdp, dsa, dense, moe, gdp_index, sparse_index, key, true,
                options, |_| Ok(()),
            )
            .unwrap();
            order.group(&mut plan.dags).unwrap();
            let launches = rec.into_launches();
            let mut rest = launches.as_slice();
            let (mut recurrent, mut scans, mut merged, mut gathers) = (0, 0, 0, 0);
            for dag in &mut plan.dags {
                let (calls, next) = rest.split_at(launches_in(&dag.nodes));
                rest = next;
                if dag.nodes.is_empty() {
                    continue;
                }
                let roles = planned(&dag.nodes, calls).expect("a kernel without a role");
                let count = |r: Role| roles.iter().filter(|&&x| x == r).count();
                let has = |r: Role| count(r) > 0;
                recurrent += usize::from(has(Role::Recurrent));
                gathers += usize::from(has(Role::Gather));
                assert!(!has(Role::Recurrent) || !(has(Role::Scan) || has(Role::Gather) || has(Role::Index)));
                if has(Role::Scan) {
                    assert!(has(Role::Select) && !has(Role::Gather) && !has(Role::Attention), "{ctx_bucket} {order:?}");
                    scans += 1;
                    merged += usize::from(has(Role::Index));
                    // The product of a tile of keys and its scores.
                    let products = dag.nodes.iter().zip(&roles).filter(|(n, r)| **r == Role::Scan && !matches!(n.op, Operation::Tpc(_))).count();
                    assert!(products > 0 && products < count(Role::Scan), "{ctx_bucket} {order:?}: {products} scan products");
                    if !has(Role::Index) {
                        assert_eq!(count(Role::Scan) + count(Role::Select), roles.len(), "a panel holds its scan alone");
                    }
                }
                let mut nodes: Vec<Node> = dag.nodes.iter().map(|n| Node { op: n.op.clone(), after: n.after.clone() }).collect();
                for (node, call) in nodes.iter_mut().filter(|n| matches!(n.op, Operation::Tpc(_))).zip(calls) {
                    node.op = Operation::Tpc(call.launch(host).unwrap());
                }
                let listed = Listed::of(&nodes, calls).expect("two roles for one step");
                let wired = Dag::with_tiled_reuse(nodes, &[base, sram], &dag.reuse).unwrap();
                let issued = options.order_of(&dag.kind).issue(wired, &mut Vec::new()).unwrap();
                let followed = listed.follow(&issued).expect("a step lost its role");
                let sorted = |mut r: Vec<Role>| {
                    r.sort_unstable();
                    r
                };
                assert_eq!(sorted(followed.to_vec()), sorted(roles));
                for (node, role) in issued.iter().zip(followed.iter()) {
                    assert_eq!(matches!(node.op, Operation::Edma(_)), *role == Role::Copy);
                }
            }
            assert!(rest.is_empty());
            assert!(recurrent >= gdp_index.len() && gathers > 0 && scans > 0);
            let joins = ctx_bucket <= 32_768 || order != PrefillDagOrder::Listed;
            assert_eq!(merged > 0, joins, "{ctx_bucket} {order:?}: {merged} of {scans} scans share the index program");
            eprintln!("  [roles] stage {} ctx={ctx_bucket} {order:?}: recurrent={recurrent} scan={scans} (merged {merged}) gather={gathers}", arena.rank);
        }
    }
}

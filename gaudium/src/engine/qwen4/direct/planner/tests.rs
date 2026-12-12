use super::*;
use crate::engine::qwen4::tests::spec_35b;
use std::sync::OnceLock;

fn real() -> &'static DecodePlan {
    static PLAN: OnceLock<DecodePlan> = OnceLock::new();
    PLAN.get_or_init(|| DecodePlan::build(&spec_35b()).unwrap())
}

#[test]
fn released_graph_has_exact_coverage_and_refuses_partial_execution() {
    let p = real();
    assert_eq!(p, &DecodePlan::build(&spec_35b()).unwrap());
    assert_eq!(p.views, 1520);
    assert_eq!(p.levels.iter().map(Vec::len).sum::<usize>(), 1896);
    assert_eq!(p.shapes.len(), 18);
    assert_eq!(p.shapes.values().sum::<usize>(), 1255);
    assert_eq!(p.tiles.len(), 1427);
    assert_eq!(p.tiles.iter().filter(|t| t.second.is_some()).count(), 50);
    assert_eq!(
        p.tiles.iter().filter(|t| t.routed_slot.is_some()).count(),
        640
    );
    assert_eq!(p.unsupported.len(), 30);
    assert_eq!(p.other_ops.values().sum::<usize>(), 691);
    let down = p.tiles.iter().find(|t| t.node == "L2_mw_w3_0").unwrap();
    assert_eq!((down.k, down.n, down.routed_slot), (512, 2048, Some(0)));
    assert_eq!(down.weight, "L2_EW3");
    assert!(p.unsupported.values().all(|s| s.output == "f32"));
    assert_eq!(p.unsupported["L3_pv"].output, "f32");
    assert!(!p.unsupported["L3_pv"].transpose_b);
    let lm: Vec<_> = p.tiles.iter().filter(|t| t.node == "logits_gemm").collect();
    assert_eq!(lm.len(), 61);
    assert_eq!(
        lm.last().unwrap().column + lm.last().unwrap().n as u64,
        248320
    );
    assert_eq!(p.activations["L1_ple_emb"].first, 0);
    assert_eq!(p.activations["logits"].last, p.levels.len() - 1);
    assert!(p.tiles.iter().any(|t| t.node == "L1_ple_k_gemm"));
    assert!(p.require_complete().is_err());
    let mut spec = spec_35b();
    spec.gdn_k_dim = 64;
    assert!(DecodePlan::build(&spec).is_err());
    spec.gdn_k_dim = 128;
    spec.fp8_moe_experts = true;
    assert!(DecodePlan::build(&spec).is_err());
}

#[test]
fn full_step_handoffs_and_views_stay_in_sram() {
    let p = real();
    let backing = Arena::sram(SRAM_BYTES).unwrap().backing();
    let start = backing.address() + SRAM_BYTES - p.scratch_bytes;
    let mut end = backing.address();
    let mut hot: Vec<_> = p.hot.values().collect();
    hot.sort_by_key(|s| s.address());
    for &s in hot {
        assert!(backing.contains(s) && s.address() >= end);
        assert_eq!(s.address() % CACHE_LINE, 0);
        end = s.address() + s.bytes();
    }
    assert_eq!(end + p.remaining, start);
    assert_eq!(
        p.hot.keys().filter(|n| n.ends_with("_W_router")).count(),
        22
    );
    assert_eq!(p.hot.keys().filter(|n| n.ends_with("_W_inj")).count(), 80);
    assert_eq!(p.hot.keys().filter(|n| n.ends_with("_W_ba")).count(), 30);
    assert!(p
        .hot
        .keys()
        .all(|n| !n.ends_with("_s0") && !n.contains("cache")));
    for a in p.activations.values() {
        assert!(backing.contains(a.span) && a.span.address() >= start);
        assert!(a.first <= a.last && a.last < p.levels.len());
    }
    for l in 0..40 {
        let at = |suffix: &str| &p.activations[&format!("L{l}_{suffix}")];
        let r = at("R_out");
        assert_eq!(r.span.bytes(), 16384);
        if l < 39 {
            assert!(r.last > r.first);
        }
        for (name, group, bytes) in [
            ("x2", "xg2", 4096),
            ("gu", "GU", 2048),
            ("a2", "ACT", 1024),
            ("y2", "yb2", 4096),
        ] {
            for i in 0..8 {
                let slice = at(&format!("mw_{name}_{i}"));
                let full = at(&format!("mw_{group}"));
                assert_eq!(slice.span, full.span.subspan(i * bytes, bytes).unwrap());
                assert_eq!((slice.first, slice.last), (full.first, full.last));
            }
        }
    }
}

#[test]
fn allocation_reuses_only_completed_blocks_even_when_start_and_end_coincide() {
    let block = |first, last, bytes| Block {
        first,
        last,
        bytes,
        members: vec![],
        offset: 0,
    };
    let mut b = [block(1, 3, 129), block(3, 3, 128), block(4, 4, 256)];
    assert!(place(&mut b, 383).is_err());
    assert_eq!(place(&mut b, 384), Ok(384));
    assert_eq!(b.map(|x| x.offset), [0, 256, 0]);
    assert!(place(&mut [block(0, 0, u64::MAX)], u64::MAX).is_err());
}

#[test]
fn schedule_respects_single_grouped_and_data_dependencies_and_rejects_cycles() {
    let mut g = GraphBuilder::new("schedule");
    let x = g.add_intermediate("x", SynDataType::Bf16, &[1, 1]);
    let a = g.add_node("a", "a", &[], &[], &[]);
    let b = g.add_node("b", "b", &[], &[x], &[]);
    let c = g.add_node("c", "c", &[x], &[], &[]);
    let d = g.add_node("d", "d", &[], &[], &[]);
    g.add_dependency(a, b);
    g.add_dependencies(&[a, c], &[d]);
    let run = |g: &GraphBuilder| schedule(g, &g.node_io_views(), &BTreeSet::new());
    assert_eq!(run(&g).unwrap().level, [0, 1, 2, 3]);
    g.add_dependency(d, b);
    assert!(run(&g).is_err());
    g.set_user_exec_order(Some(1));
    assert!(g.direct_dependencies().is_err());
    let mut bad = GraphBuilder::new("missing");
    let y = bad.add_intermediate("y", SynDataType::Bf16, &[1]);
    bad.add_node("b", "b", &[y], &[], &[]);
    assert!(run(&bad).is_err());
}

#[test]
fn both_engine_descriptors_cover_each_planned_tile_and_reject_missing_routes() {
    let mut hbm = Arena::hbm(0x1001_6000_0000_0000, 80 << 30).unwrap();
    let mut banks = BTreeMap::new();
    let ids = [255, 5, 7, 100, 203, 119, 0, 1];
    for t in &real().tiles {
        let bank = *banks
            .entry(&t.weight)
            .or_insert_with(|| hbm.persistent(t.bank_bytes, 4096).unwrap());
        let route = t.routed_slot.map(|_| &ids);
        let gemm = t.bind(bank, route).unwrap();
        assert_eq!(gemm.tile_count(), 1);
        assert_eq!(gemm.dimensions(), [1, t.k, t.n]);
        assert_ne!(
            gemm.descriptor(0, 0, 0).unwrap(),
            gemm.descriptor(0, 1, 0).unwrap()
        );
        assert!(t
            .bind(bank.subspan(0, bank.bytes() - 2).unwrap(), route)
            .is_err());
        if t.routed_slot.is_some() {
            assert!(!t.weight.ends_with("_s0"));
            assert!(t.bind(bank, None).is_err());
            assert!(t.bind(bank, Some(&[1; 8])).is_err());
            assert!(t.bind(bank, Some(&[0, 1, 2, 3, 4, 5, 6, 256])).is_err());
            let mut swapped = ids;
            swapped.rotate_left(1);
            assert_ne!(gemm, t.bind(bank, Some(&swapped)).unwrap());
        } else {
            assert!(t.bind(bank, Some(&ids)).is_err());
        }
    }
}

#[test]
fn paired_and_wide_packing_preserve_bf16_bits_and_column_order() {
    let p = real();
    let t = p.tiles.iter().find(|t| t.node == "L0_gate_gemm").unwrap();
    assert_eq!(t.second.as_ref().unwrap().0, "L0_up_gemm");
    let half = super::super::MATRIX / 2;
    let mut a = vec![0; half];
    let mut b = vec![0; half];
    a[half - 2..].copy_from_slice(&0x8000u16.to_le_bytes());
    b[..2].copy_from_slice(&0xbf80u16.to_le_bytes());
    assert!(t.pack(&a, None).is_err());
    assert!(t.pack(&a, Some(&b[2..])).is_err());
    let packed = t.pack(&a, Some(&b)).unwrap();
    let left = ((K - 1) * N + N / 2 - 1) as usize * 2;
    assert_eq!(&packed[left..left + 2], &a[half - 2..]);
    assert_eq!(&packed[N as usize..N as usize + 2], &b[..2]);
    assert!(t.output.contains(p.activations["L0_gate"].span));
    assert!(t.output.contains(p.activations["L0_up"].span));
    let wide: Vec<_> = p
        .tiles
        .iter()
        .filter(|t| t.node == "L0_qkvz_gemm")
        .collect();
    assert_eq!(wide.len(), 3);
    let mut rows = vec![0; 12 * 2 * half];
    rows[8 * 2 * half..][..2].copy_from_slice(&b[..2]);
    assert_eq!(&wide[2].pack(&rows, None).unwrap()[..2], &b[..2]);
    for (j, item) in wide.iter().enumerate() {
        assert_eq!(
            item.output,
            p.activations["L0_qkvz"]
                .span
                .subspan(j as u64 * 8192, 8192)
                .unwrap()
        );
    }
}

#[test]
fn simultaneously_live_physical_writes_never_overlap_across_the_trunk() {
    let spec = spec_35b();
    let g = graphs::build_q4_decode_step_graph_mode(&spec, KV_CHUNK, 1, true, true, &[]);
    let p = real();
    // The external PLE input starts live before the first compute step.
    let mut writes = vec![("L1_ple_emb", &p.activations["L1_ple_emb"])];
    for (i, node) in g.node_io_views().iter().enumerate() {
        if !connect(&g, i, node, &mut Links::new()).unwrap() {
            for t in node
                .outputs
                .iter()
                .filter(|t| !t.persistent || t.name == "logits")
            {
                let a = &p.activations[t.name];
                assert_eq!(t.bytes, a.span.bytes());
                writes.push((t.name, a));
            }
        }
    }
    writes.sort_by_key(|(_, a)| a.first);
    let mut live = Vec::<(&str, &Allocation)>::new();
    for (name, a) in writes {
        live.retain(|(_, b)| b.last >= a.first);
        for &(other, b) in &live {
            assert!(
                a.span.address() + a.span.bytes() <= b.span.address()
                    || b.span.address() + b.span.bytes() <= a.span.address(),
                "overlapping active writes to {name} and {other} at level {}",
                a.first
            );
        }
        live.push((name, a));
    }
}

#[test]
fn output_tiles_form_a_complete_ordered_partition_including_the_head_tail() {
    let mut ends = BTreeMap::<&str, (u64, u64)>::new();
    let plan = real();
    for t in &plan.tiles {
        let (col, address) = ends.entry(&t.node).or_insert((0, t.output.address()));
        assert_eq!(t.column, *col);
        assert_eq!(t.output.address(), *address);
        assert_eq!(t.output.bytes(), u64::from(t.n) * 2);
        *address += t.output.bytes();
        *col += u64::from(t.n);
        if t.routed_slot.is_some() {
            assert_eq!(t.bank_bytes, 256 * 2 * u64::from(t.k) * u64::from(t.n));
        }
    }
    assert_eq!(ends.len() + 50 + plan.unsupported.len(), 1255);
    assert_eq!(ends["logits_gemm"].0, 248320);
    assert_eq!(ends["L0_attn_gemm"].0, 2048);
}

#[test]
fn down_weight_packing_preserves_bf16_and_rejects_wrong_expert_extent() {
    let down = real()
        .tiles
        .iter()
        .find(|t| t.node == "L0_mw_w3_7")
        .unwrap();
    let mut w = vec![0u8; super::super::DOWN];
    w[1024..1026].copy_from_slice(&0x8000u16.to_le_bytes());
    w[2..4].copy_from_slice(&0xbf80u16.to_le_bytes());
    let packed = down.pack(&w, None).unwrap();
    assert_eq!(packed[2..4], 0x8000u16.to_le_bytes());
    assert_eq!(packed[4096..4098], 0xbf80u16.to_le_bytes());
    assert!(down.pack(&w[2..], None).is_err());
    assert!(down.pack(&w, Some(&w)).is_err());
}

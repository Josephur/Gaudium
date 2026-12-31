//! Tests of the plan of a whole decode step, in BF16 and FP8.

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
    assert_eq!(p.levels.iter().map(Vec::len).sum::<usize>(), 1806);
    assert_eq!(p.shapes.len(), 18);
    assert_eq!(p.shapes.values().sum::<usize>(), 1255);
    assert_eq!(p.tiles.len(), 1427);
    assert_eq!(p.tiles.iter().filter(|t| t.second.is_some()).count(), 50);
    assert_eq!(
        p.tiles.iter().filter(|t| t.routed_slot.is_some()).count(),
        640
    );
    assert!(p.unsupported.is_empty());
    assert_eq!(p.attention.len(), 30);
    assert_eq!(p.other_ops.values().sum::<usize>(), 601);
    let down = p.tiles.iter().find(|t| t.node == "L2_mw_w3_0").unwrap();
    assert_eq!((down.k, down.n, down.routed_slot), (512, 2048, Some(0)));
    assert_eq!(down.weight, "L2_EW3");
    assert!(p.attention.values().all(|a| a.shape.output == "f32"));
    assert!(!p.attention["L3_pv"].shape.transpose_b);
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
    spec.qwen4.as_mut().unwrap().output_gate_sigmoid = false;
    assert!(DecodePlan::build(&spec).is_err());
    spec.qwen4.as_mut().unwrap().output_gate_sigmoid = true;
    spec.gdn_k_dim = 64;
    assert!(DecodePlan::build(&spec).is_err());
    spec.gdn_k_dim = 128;
    spec.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8;
    assert!(DecodePlan::build(&spec).is_err());
}

fn fp8_spec(dense: bool) -> ModelSpec {
    super::super::decode::resolved_fp8_spec(dense)
}

/// The FP8 plan places every product but lowers none of them yet: execution
/// stays refused until FP8 descriptors and casts exist.
#[test]
fn fp8_plans_place_their_products_and_refuse_execution() {
    for (dense, scaled) in [(true, 100), (false, 0)] {
        let p = DecodePlan::build(&fp8_spec(dense)).unwrap();
        let fp8 = |kind: &str| p.shapes.iter().filter(|(s, _)| s.operands == kind).map(|(_, n)| n).sum::<usize>();
        assert_eq!(fp8("fp8_scaled"), scaled);
        assert_eq!(fp8("fp8"), if dense { 760 } else { 640 });
        assert!(p.unsupported.values().all(|s| s.operands != "bf16"));
        assert_eq!(p.unsupported.len(), fp8("fp8_scaled") + fp8("fp8"));
        assert!(p.tiles.iter().all(|t| !t.node.contains("_mw_")));
        assert!(p.require_complete().is_err());
    }
}

/// FP8 changes only the weight prefix: each FP8 matrix keeps half its BF16
/// bytes plus one FP32 scale per output channel, and each cast site adds its
/// scalar pair. Everything else is identical.
#[test]
fn fp8_layouts_shrink_only_the_converted_matrices() {
    const DENSE: [&str; 8] = ["W_qkvz", "W_o", "W_qg", "W_k", "W_v", "W_gate", "W_up", "W_down"];
    for dense in [true, false] {
        for ctx in [4096, 262_144, 1_048_576] {
            let bf16 = RowsPlan::build_ctx_capped(&spec_35b(), 1, ctx, 8).unwrap().layout;
            let fp8 = RowsPlan::build_ctx_capped(&fp8_spec(dense), 1, ctx, 8).unwrap().layout;
            assert_eq!(
                (fp8.kv, fp8.recurrent, fp8.step_io),
                (bf16.kv, bf16.recurrent, bf16.step_io)
            );
            let half: BTreeMap<_, _> = fp8.weights_iter().collect();
            let mut scales = 0;
            for (name, bytes) in bf16.weights_iter() {
                let field = name.split_once('_').filter(|(l, _)| l.starts_with('L')).map(|(_, f)| f);
                let converted = field.is_some_and(|f| {
                    ["EW12", "EW3"].contains(&f) || dense && DENSE.contains(&f)
                });
                if converted {
                    assert_eq!(half[name], bytes / 2, "{name}");
                    // A per-channel table, or the folded scale its consumer applies.
                    let scale = ["scale", "eff"]
                        .iter()
                        .filter_map(|t| half.get(format!("{name}_{t}").as_str()))
                        .copied()
                        .collect::<Vec<_>>();
                    let [scale] = scale[..] else { panic!("{name} needs one scale table") };
                    let channels = match field {
                        Some("EW12") => 256 * 1024,
                        Some("EW3") => 256 * 2048,
                        _ => scale / 4,
                    };
                    assert_eq!(scale, 4 * channels, "{name}");
                    assert!(scale * 64 <= bytes, "{name}");
                    scales += 1;
                } else {
                    assert_eq!(half.get(name), Some(&bytes), "{name}");
                }
            }
            assert_eq!(scales, if dense { 40 * 2 + 30 + 40 * 4 + 10 * 3 } else { 80 });
            assert!(fp8.bytes() < bf16.bytes());
        }
    }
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
fn a_resident_weight_binds_in_sram_only_at_its_own_place() {
    let p = real();
    let mut seen = 0;
    for t in &p.tiles {
        let Some(own) = t.resident else { continue };
        seen += 1;
        assert_eq!(p.hot[&t.weight], own);
        let bound = t.bind(own, None).unwrap().matrix_spans()[1];
        assert_eq!(bound, (own.address(), own.bytes()));
        let other = p.hot.values().find(|&&s| s != own && s.bytes() == own.bytes()).unwrap();
        assert!(t.bind(*other, None).is_err());
        assert!(t.bind(t.input, None).is_err());
    }
    assert_eq!(seen, 172);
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
    b[..2].copy_from_slice(&0x7f81u16.to_le_bytes());
    assert!(t.pack(&a, None).is_err());
    assert!(t.pack(&a, Some(&b[2..])).is_err());
    let packed = t.pack(&a, Some(&b)).unwrap();
    let left = ((K - 1) * N + N / 2 - 1) as usize * 2;
    let mut expected = vec![0; 2 * half];
    expected[left..left + 2].copy_from_slice(&a[half - 2..]);
    expected[N as usize..N as usize + 2].copy_from_slice(&b[..2]);
    assert_eq!(packed, expected);
    assert!(t.output.contains(p.activations["L0_gate"].span));
    assert!(t.output.contains(p.activations["L0_up"].span));
    let wide: Vec<_> = p
        .tiles
        .iter()
        .filter(|t| t.node == "L0_qkvz_gemm")
        .collect();
    assert_eq!(wide.len(), 3);
    let mut rows = vec![0; 12 * 2 * half];
    let tile_bytes = 4 * 2 * half;
    let bits = [0x0001u16, 0xff80, 0xffc1];
    for (j, bits) in bits.into_iter().enumerate() {
        rows[j * tile_bytes + 2..][..2].copy_from_slice(&bits.to_le_bytes());
    }
    for (j, item) in wide.iter().enumerate() {
        let mut expected = vec![0; tile_bytes];
        expected[8192..8194].copy_from_slice(&bits[j].to_le_bytes());
        assert_eq!(item.pack(&rows, None).unwrap(), expected);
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
    let g = graphs::build_q4_direct_decode_step_graph(&spec, KV_CHUNK, 1);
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
        assert_eq!(t.output.bytes(), u64::from(t.n) * if t.f32 { 4 } else { 2 });
        assert_eq!(t.f32, t.weight.ends_with("_W_router"));
        *address += t.output.bytes();
        *col += u64::from(t.n);
        if t.routed_slot.is_some() {
            assert_eq!(t.bank_bytes, 256 * 2 * u64::from(t.k) * u64::from(t.n));
        }
    }
    assert_eq!(
        ends.len() + 50 + plan.unsupported.len() + plan.attention.len(),
        1255
    );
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
    let mut expected = vec![0; w.len()];
    expected[2..4].copy_from_slice(&0x8000u16.to_le_bytes());
    expected[4096..4098].copy_from_slice(&0xbf80u16.to_le_bytes());
    assert_eq!(packed, expected);
    assert!(down.pack(&w[2..], None).is_err());
    assert!(down.pack(&w, Some(&w)).is_err());
}

fn model_hbm() -> Span {
    Arena::hbm(0x1001_6000_0000_0000, real().storage.bytes() + CACHE_LINE)
        .unwrap()
        .backing()
}

#[test]
fn one_slab_covers_model_storage_and_exchanges_every_pair() {
    use crate::engine::qwen4::{classify, BufKind};
    let p = real();
    let hbm = model_hbm();
    let bytes = p.storage.bytes();
    assert_eq!(bytes, 70_431_587_840);
    assert_eq!(
        (
            p.storage.weights,
            p.storage.kv,
            p.storage.recurrent,
            p.storage.step_io
        ),
        (70_044_695_680, 96_993_280, 289_898_496, 384)
    );
    assert!(p.bind_storage(hbm.subspan(0, bytes - 1).unwrap()).is_err());
    assert!(p.bind_storage(hbm.subspan(1, bytes).unwrap()).is_err());
    assert!(p.bind_storage(p.hot["L0_W_router"]).is_err());
    let data = hbm.subspan(0, bytes).unwrap();
    let alloc = p.bind_storage(data).unwrap();
    let g = graphs::build_q4_direct_decode_step_graph(&spec_35b(), KV_CHUNK, 1);
    let mut pairs = BTreeSet::new();
    let mut used = Vec::new();
    for (name, _, _, n) in g.persistent_tensor_specs() {
        let (a, b) = match classify(&name) {
            BufKind::Pair { pair, side } => {
                if side == 1 {
                    continue;
                }
                assert!(pairs.insert(pair.clone()));
                let other = format!("{pair}_out");
                let x = alloc.tensor(&name, false).unwrap();
                let y = alloc.tensor(&name, true).unwrap();
                assert_eq!(y, alloc.tensor(&other, false).unwrap());
                assert_eq!(x, alloc.tensor(&other, true).unwrap());
                assert!(!x.overlaps(y));
                (x, Some(y))
            }
            BufKind::Kv | BufKind::Ckpt | BufKind::State => {
                let span = alloc.tensor(&name, false).unwrap();
                assert_eq!(span, alloc.tensor(&name, true).unwrap());
                (span, None)
            }
            _ => continue,
        };
        for span in std::iter::once(a).chain(b) {
            assert!(data.contains(span));
            assert_eq!(span.address() % CACHE_LINE, 0);
            assert_eq!(span.bytes(), n);
            assert!(used.iter().all(|&s| !span.overlaps(s)));
            used.push(span);
        }
    }
    assert_eq!(p.storage.state_pairs(), 31);
    assert_eq!(pairs.len(), 31);
    for name in ["L1_ple_emb", "logits"] {
        assert_eq!(alloc.tensor(name, false).unwrap(), p.activations[name].span);
    }
    for name in ["L0_EW12_s0", "L40_cs_in", "missing"] {
        assert!(alloc.tensor(name, false).is_err());
    }
}

#[test]
fn one_snapshot_addresses_both_expert_banks_in_every_layer() {
    let p = real();
    let mem = p.bind_storage(model_hbm()).unwrap();
    let mut routes =
        std::array::from_fn(|l| std::array::from_fn(|s| ((l * 13 + s * 17) % 256) as u32));
    let matrices = mem.matrices(&routes).unwrap();
    assert_eq!(matrices.len(), 1427);
    let mut hits = [[[0; 2]; 8]; 40];
    for (t, g) in p.tiles.iter().zip(matrices) {
        let bank = mem.tensor(&t.weight, false).unwrap();
        let [(x, xn), (b, bn), (y, yn)] = g.matrix_spans();
        assert_eq!((x, xn), (t.input.address(), t.input.bytes()));
        assert_eq!((y, yn), (t.output.address(), t.output.bytes()));
        assert_eq!(bn, 2 * u64::from(t.k) * u64::from(t.n));
        if let Some(s) = t.routed_slot {
            let (l, part) = crate::engine::qwen4::split_layer(&t.weight).unwrap();
            hits[l][s][usize::from(part == "EW3")] += 1;
            assert_eq!(b, bank.address() + u64::from(routes[l][s]) * bn);
            assert_eq!(bank.bytes(), bn * 256);
        } else {
            assert_eq!(b, bank.address() + 2 * t.column * u64::from(t.k));
        }
        if let Some((_, second)) = &t.second {
            assert!(mem.tensor(second, false).is_err());
        }
    }
    assert_eq!(hits, [[[1; 2]; 8]; 40]);
    routes[39][7] = routes[39][0];
    assert!(mem.matrices(&routes).is_err());
    routes[39][7] = 256;
    assert!(mem.matrices(&routes).is_err());
}

#[test]
fn attention_planes_preserve_graph_layout_and_all_fp32_bytes() {
    use g2cf_mme_desc::BLayout;
    let p = real();
    let mem = p.bind_storage(model_hbm()).unwrap();
    let mut products = 0;
    let mut words = 0;
    for (name, op) in &p.attention {
        let s = &op.shape;
        let [a, b, c] = op
            .operands
            .each_ref()
            .map(|n| mem.tensor(n, false).unwrap());
        assert_eq!(model_hbm().contains(b), name.ends_with("_qsa_dot"));
        let batch = mem.attention(name).unwrap();
        assert_eq!(batch.len() as u64, s.batch);
        let kn = name.ends_with("_pv");
        for (i, g) in batch.iter().enumerate() {
            products += 1;
            assert_eq!(g.b_layout(), if kn { BLayout::Kn } else { BLayout::Nk });
            assert_eq!(
                g.row_strides().map(u64::from),
                [s.k, if kn { s.n } else { s.k }, s.n]
            );
            assert_eq!(g.dimensions().map(u64::from), [s.m, s.k, s.n]);
            assert_eq!(
                g.matrix_spans(),
                [a, b, c].map(|x| {
                    let n = x.bytes() / s.batch;
                    (x.address() + i as u64 * n, n)
                })
            );
            for t in 0..g.tile_count() {
                for engine in 0..2 {
                    g.descriptor(t, engine, 0).unwrap();
                }
            }
            words += g.matrix_spans()[2].1 / 4;
        }
        assert!(op
            .bind([a, b, c.subspan(0, c.bytes() - 4).unwrap()])
            .is_err());
        assert!(op.bind([a, b, b.subspan(0, c.bytes()).unwrap()]).is_err());
        let mut invalid = op.clone();
        invalid.shape.transpose_b = !invalid.shape.transpose_b;
        assert!(invalid.bind([a, b, c]).is_err());
    }
    assert_eq!((products, words), (50, 430080));
    assert!(mem.attention("L0_qk").is_err());
}

#[test]
fn resident_dags_own_all_live_outputs_until_drain() {
    let (p, g) = DecodePlan::resident(&spec_35b()).unwrap();
    let order = resident_schedule(&g, &g.node_io_views()).unwrap();
    assert_eq!(p.levels.len(), GROUPS + 1);
    assert_eq!(p.attention.len(), 30);
    assert!(p.unsupported.is_empty());
    assert_eq!(p.tiles.len() + 40, real().tiles.len());
    let data = Arena::hbm(0x1001_6000_0000_0000, p.storage.bytes())
        .unwrap()
        .backing();
    let bindings = p.bind_storage(data).unwrap();
    for layer in 0..40 {
        let name = format!("L{layer}_attn_gemm");
        let mut projection = p.tiles.iter().filter(|t| t.node == name);
        let tile = projection.next().unwrap();
        assert!(projection.next().is_none());
        let bank = bindings.tensor(&tile.weight, false).unwrap();
        assert_eq!(bank.bytes(), 4096 * 2048 * 2);
        let product = tile.bind(bank, None).unwrap();
        assert_eq!(product.dimensions(), [1, 4096, 2048]);
        assert_eq!(product.row_strides(), [4096, 2048, 2048]);
        assert_eq!(product.tile_count(), 2);
        assert_eq!(tile.column, 0);
        assert!(tile.weight == format!("L{layer}_W_o"));
    }
    for (index, node) in g.node_io_views().iter().enumerate() {
        for tensor in node
            .inputs
            .iter()
            .chain(&node.outputs)
            .filter(|t| !t.persistent)
        {
            let a = &p.activations[tensor.name];
            assert!((a.first..=a.last).contains(&order.level[index]));
            assert_eq!(a.span.bytes(), tensor.bytes);
        }
    }
    eprintln!(
        "resident data {} hot {} scratch {} remaining {}",
        p.storage.bytes(),
        p.hot.values().map(|s| s.bytes()).sum::<u64>(),
        p.scratch_bytes,
        p.remaining
    );
}

#[test]
fn token_plan_keeps_the_hot_set_and_moves_only_late_cache_gathers() {
    let spec = spec_35b();
    let (base, _) = DecodePlan::resident(&spec).unwrap();
    let (plan, _) = DecodePlan::token(&spec).unwrap();
    assert_eq!(plan.hot, base.hot);
    assert_eq!(plan.levels, base.levels);
    assert_eq!(plan.tiles.len(), base.tiles.len());
    assert_eq!(plan.unsupported, base.unsupported);
    assert!(plan.scratch_bytes <= base.scratch_bytes);
    assert_eq!(
        (plan.storage.weights, plan.storage.kv, plan.storage.recurrent),
        (base.storage.weights, base.storage.kv, base.storage.recurrent)
    );
    // Seven attention layers from layer 15 on, key and value gathers.
    const MOVED: u64 = 14 * 2_228_224;
    assert_eq!(plan.storage.step_io, base.storage.step_io + MOVED);
    assert_eq!(plan.storage.bytes(), base.storage.bytes() + MOVED);
    assert_eq!(plan.activations.len() + 14, base.activations.len());
    // One writer per scratch byte: nothing is released inside the token.
    assert!(plan
        .activations
        .values()
        .all(|a| (a.first, a.last) == (0, GROUPS)));
    let hbm = model_hbm();
    let data = Arena::hbm(hbm.address(), plan.storage.bytes())
        .unwrap()
        .backing();
    let bindings = plan.bind_storage(data).unwrap();
    let mut moved = Vec::new();
    for layer in (3..LAYERS).step_by(4) {
        for field in ["kg", "vg"] {
            let name = format!("L{layer}_{field}");
            let span = bindings.tensor(&name, false).unwrap();
            assert_eq!(plan.activations.contains_key(&name), layer < 15, "{name}");
            if layer >= 15 {
                assert_eq!(span.bytes(), 2_228_224);
                assert!(span.address() >= data.address() + base.storage.bytes());
                assert!(moved.iter().all(|m: &Span| !m.overlaps(span)));
                moved.push(span);
            }
        }
    }
    assert_eq!(moved.len(), 14);
}

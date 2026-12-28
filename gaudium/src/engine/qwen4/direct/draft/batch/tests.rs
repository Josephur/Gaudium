use super::*;
use crate::engine::shared::drafts::dflash2::DFlash2;
use crate::engine::qwen4::{
    direct::draft::{
        store::{Checkpoint, Options},
        DraftPlan, Geometry,
    },
    tests::{drafter_cfg, spec_35b},
};
use crate::safetensors::{LazyRows, SafetensorsStore};
use g2cf_exec::arena::{Arena, SRAM_BYTES};
use std::sync::Arc;

const HBM: u64 = 0x1001_6000_0000_0000;
const DV: u64 = 98_304;

fn cfg(nvd: u64, ring: bool) -> DFlash2Cfg {
    let mut dc = drafter_cfg();
    dc.nvd = nvd;
    dc.plan_context(DIRECT_LMAX, 64, ring);
    dc
}

fn b2_plan(nvd: u64, ring: bool) -> BatchedDraftPlan {
    BatchedDraftPlan::build(&spec_35b(), &cfg(nvd, ring), BatchGeometry::b2_k3()).unwrap()
}

struct Site {
    weights: Span,
    lanes: Vec<Span>,
    scratch: Span,
    external: BTreeMap<String, Span>,
}

fn site(p: &BatchedDraftPlan, layout: Layout) -> Site {
    let mut hbm = Arena::hbm(HBM, 8 << 30).unwrap();
    let weights = hbm.persistent(p.weights.bytes(), CACHE_LINE).unwrap();
    let lanes = (0..p.geometry.lanes)
        .map(|_| hbm.persistent(p.lane.bytes(), CACHE_LINE).unwrap())
        .collect();
    let external = p
        .inputs
        .iter()
        .chain(&p.shared)
        .map(|(name, &bytes)| (name.clone(), hbm.persistent(bytes, CACHE_LINE).unwrap()))
        .collect();
    let scratch_bytes = p.scratch_bytes(layout);
    let scratch = if scratch_bytes <= SRAM_BYTES {
        Arena::sram(SRAM_BYTES)
            .unwrap()
            .persistent(scratch_bytes, CACHE_LINE)
            .unwrap()
    } else {
        hbm.persistent(scratch_bytes, CACHE_LINE).unwrap()
    };
    Site {
        weights,
        lanes,
        scratch,
        external,
    }
}

fn inside(outer: Span, (address, bytes): (u64, u64)) -> bool {
    address >= outer.address() && address + bytes <= outer.address() + outer.bytes()
}

#[test]
fn b2_shared_weights_and_lane_storage_match_every_single_lane_prompt_width() {
    let spec = spec_35b();
    for (nvd, ring) in [(DV, true), (0, false)] {
        let dc = cfg(nvd, ring);
        let b2 = BatchedDraftPlan::build(&spec, &dc, BatchGeometry::b2_k3()).unwrap();
        let single_ref = DraftPlan::build(
            &spec,
            &dc,
            Geometry {
                rows: K3_ROWS_PER_LANE,
                lmax: DIRECT_LMAX,
            },
        )
        .unwrap();

        // Shared weights hold every drafter weight EXCEPT per-lane `df_nofix`.
        assert!(!b2.weights.contains("df_nofix"));
        let want_weight_count = if nvd > 0 { 95 } else { 93 };
        assert_eq!(b2.weights.regions().count(), want_weight_count);
        // (one lane keeps the bound of its rings in its state, that of linear caches in its weights)
        assert_eq!(
            b2.weights.bytes() + if ring { 0 } else { CACHE_LINE },
            single_ref.storage.weights,
            "shared weights equal single-lane weights but for a 128B df_nofix slot"
        );

        // Per-lane storage is identical across B=2 and every single-lane prompt width.
        for rows in WIDTHS {
            let s1 = BatchedDraftPlan::build(
                &spec,
                &dc,
                BatchGeometry::single_lane(rows, DIRECT_LMAX),
            )
            .unwrap();
            assert_eq!(s1.weights, b2.weights, "weights mismatch at rows={rows}");
            assert_eq!(s1.lane, b2.lane, "lane storage mismatch at rows={rows}");
        }

        // `df_nofix` sits strictly outside the zeroed prefix of a lane slab.
        let s = site(&b2, Layout::Whole);
        for j in 0..BATCH_LANES {
            let slab = s.lanes[j];
            let cleared = b2.lane.cleared(slab).unwrap();
            let bound = b2.lane.bound_span(slab).unwrap();
            assert_eq!(cleared.address(), slab.address());
            assert_eq!(cleared.bytes(), b2.lane.caches + b2.lane.state);
            assert!(!cleared.overlaps(bound));
            assert!(slab.contains(bound));
            assert_eq!(bound.bytes(), 8);
            assert!(bound.address().is_multiple_of(CACHE_LINE));
        }

        // Shared weight matrices are read ONCE across both lanes (m=8 ctx, m=16 block).
        let folded = b2
            .products
            .iter()
            .filter(|p| matches!(p.form, Form::Folded { .. }))
            .collect::<Vec<_>>();
        assert_eq!(folded.len(), 1);
        assert_eq!((folded[0].m, folded[0].k, folded[0].n), (8, 2048, 2048));

        let shared_dense = b2
            .products
            .iter()
            .filter(|p| matches!(p.form, Form::Dense | Form::Head))
            .collect::<Vec<_>>();
        // 10 ctx K/V (m=8) + 5*9 layer dense (m=16) + 1 hproj (m=16) + 1 readout (m=16) = 57.
        assert_eq!(shared_dense.len(), 57);
        for p in &shared_dense {
            let expected_m = if p.node.starts_with("ctx_") { 8 } else { 16 };
            assert_eq!(p.m, expected_m, "unexpected M on {}", p.node);
        }
        // Per-slot attention doubles (2 lanes x 5 layers x 2 = 20 Scores, 20 Mix).
        assert_eq!(
            b2.products.iter().filter(|p| p.form == Form::Scores).count(),
            20
        );
        assert_eq!(
            b2.products.iter().filter(|p| p.form == Form::Mix).count(),
            20
        );

        // B=2 weight bandwidth is ~1x single-lane for weights (shared once!), plus 2x KV attention.
        let b2_read: u64 = b2.products.iter().map(Product::weight_bytes).sum();
        let s1_read: u64 = single_ref.products.iter().map(Product::weight_bytes).sum();
        let kv_extra = b2
            .products
            .iter()
            .filter(|p| matches!(p.form, Form::Scores | Form::Mix))
            .map(Product::weight_bytes)
            .sum::<u64>()
            / 2;
        assert_eq!(b2_read, s1_read + kv_extra);
    }
}

#[test]
fn b2_layout_disjointness_alignment_and_split_embed_views() {
    for (nvd, ring) in [(DV, true), (0, false)] {
        let p = b2_plan(nvd, ring);
        // `blk_ids_all` is never materialized; `blk_embed` splits into `s0_blk_embed` + `s1_blk_embed`.
        assert!(!p.scratch.contains_key("blk_ids_all"));
        assert!(!p.scratch.contains_key("ctx_cat"));
        assert!(p.kernels.iter().any(|k| k.node == "s0_blk_embed"));
        assert!(p.kernels.iter().any(|k| k.node == "s1_blk_embed"));
        assert!(!p.kernels.iter().any(|k| k.node == "blk_embed"));
        assert_eq!(
            p.kernels
                .iter()
                .filter(|k| k.guid == "gaudium_df_convb")
                .count(),
            20
        );
        assert_eq!(
            p.kernels
                .iter()
                .filter(|k| k.guid == "gaudium_df_conv")
                .count(),
            0
        );

        // Every scratch tensor/subview is cache-line aligned and within declared bounds.
        for (name, alloc) in &p.scratch {
            assert!(alloc.offset.is_multiple_of(CACHE_LINE), "offset {name}");
            assert!(alloc.slot.is_multiple_of(CACHE_LINE), "slot {name}");
            assert!(alloc.offset + alloc.bytes <= p.scratch_peak, "peak {name}");
            assert!(alloc.slot + alloc.bytes <= p.scratch_total, "total {name}");
        }
        // For nvd=98304 + ring=2432, whole-step scratch fits well inside 48 MiB SRAM too.
        if nvd == DV && ring {
            assert!(p.scratch_total <= SRAM_BYTES);
            assert!(p.scratch_peak < p.scratch_total);
        }

        for layout in [Layout::Reused, Layout::Whole] {
            let s = site(&p, layout);
            let b = p
                .bind(s.weights, &s.lanes, s.scratch, layout, &s.external)
                .unwrap();
            assert_eq!(b.layout(), layout);

            // Check `blk_x0` halves cover `[0..65536)` with zero overlap and 128B alignment.
            let x0 = b.tensor("blk_x0").unwrap();
            let s0_x0 = b.tensor("s0_blk_x0").unwrap();
            let s1_x0 = b.tensor("s1_blk_x0").unwrap();
            assert_eq!(x0.bytes(), 65_536);
            assert_eq!(s0_x0.address(), x0.address());
            assert_eq!(s0_x0.bytes(), 32_768);
            assert_eq!(s1_x0.address(), x0.address() + 32_768);
            assert_eq!(s1_x0.bytes(), 32_768);
            assert!(!s0_x0.overlaps(s1_x0));

            // Check `s0_df_ids_blk` and `s1_df_ids_blk` are separate, disjoint, 128B-aligned slots.
            let id0 = b.tensor("s0_df_ids_blk").unwrap();
            let id1 = b.tensor("s1_df_ids_blk").unwrap();
            assert_eq!((id0.bytes(), id1.bytes()), (32, 32));
            assert!(id0.address().is_multiple_of(CACHE_LINE));
            assert!(id1.address().is_multiple_of(CACHE_LINE));
            assert!(!id0.overlaps(id1));

            // Check every split/concat pair across lanes is adjacent, disjoint, and 128B aligned.
            for (parent, left, right) in [
                ("ctx_D0_k", "s0_ctx_D0_k", "s1_ctx_D0_k"),
                ("ctx_D4_v", "s0_ctx_D4_v", "s1_ctx_D4_v"),
                ("D0_q", "s0_D0_q", "s1_D0_q"),
                ("D0_k", "s0_D0_k", "s1_D0_k"),
                ("D0_v", "s0_D0_v", "s1_D0_v"),
                ("D0_core_all", "s0_D0_core", "s1_D0_core"),
                ("blk_cand", "s0_blk_cand", "s1_blk_cand"),
                ("blk_unary", "s0_blk_unary", "s1_blk_unary"),
                ("blk_hproj", "s0_blk_hproj", "s1_blk_hproj"),
            ] {
                let p_sp = b.tensor(parent).unwrap();
                let l_sp = b.tensor(left).unwrap();
                let r_sp = b.tensor(right).unwrap();
                assert_eq!(l_sp.address(), p_sp.address(), "{parent}");
                assert_eq!(r_sp.address(), p_sp.address() + l_sp.bytes(), "{parent}");
                assert_eq!(l_sp.bytes() + r_sp.bytes(), p_sp.bytes(), "{parent}");
                assert!(!l_sp.overlaps(r_sp), "{parent}");
                assert!(l_sp.address().is_multiple_of(CACHE_LINE), "{left}");
                assert!(r_sp.address().is_multiple_of(CACHE_LINE), "{right}");
            }

            // Every kernel operand has its exact declared size and 128B alignment.
            for k in &p.kernels {
                for o in k.inputs.iter().chain(&k.outputs) {
                    let bytes = o.dims.iter().product::<u64>() * o.element.bytes();
                    let span = b.tensor(&o.name).unwrap();
                    assert_eq!(span.bytes(), bytes, "{} {}", k.node, o.name);
                    assert!(span.address().is_multiple_of(CACHE_LINE), "{}", o.name);
                }
            }
            // Every product binds cleanly and stores only inside `scratch`.
            for (prod, bound) in b.products().unwrap() {
                let weight = b.tensor(&prod.b).unwrap();
                for [_, w, c] in bound.spans() {
                    assert!(inside(weight, w) && inside(s.scratch, c), "{prod:?}");
                }
            }
        }
    }
}

#[test]
fn b2_enforces_strict_cross_lane_isolation() {
    for (nvd, ring) in [(DV, true), (0, false)] {
        let p = b2_plan(nvd, ring);
        let s = site(&p, Layout::Whole);
        let b = p
            .bind(s.weights, &s.lanes, s.scratch, Layout::Whole, &s.external)
            .unwrap();

        // 1. Physical span isolation: no `s0_*` op touches `lanes[1]` or `s1_*` inputs,
        // and no `s1_*` op touches `lanes[0]` or `s0_*` inputs.
        let s0_ext: Vec<Span> = s
            .external
            .iter()
            .filter(|(n, _)| n.starts_with("s0_"))
            .map(|(_, &sp)| sp)
            .collect();
        let s1_ext: Vec<Span> = s
            .external
            .iter()
            .filter(|(n, _)| n.starts_with("s1_"))
            .map(|(_, &sp)| sp)
            .collect();
        assert_eq!(s0_ext.len(), 4);
        assert_eq!(s1_ext.len(), 4);

        for k in &p.kernels {
            let (slot, _) = parse_slot_prefix(&k.node, BATCH_LANES).unwrap();
            let Some(lane) = slot else {
                // Every shared kernel must be provably lane-partition-preserving.
                assert!(
                    matches!(
                        k.guid.as_str(),
                        FOLD_SUM
                            | "rms_norm_fwd_bf16"
                            | "cast_bf16_to_f32"
                            | "gaudium_df_convb"
                            | "add_fwd_bf16"
                            | "silu_fwd_bf16"
                            | "mult_fwd_bf16"
                            | "gaudium_df_topk1"
                            | "gaudium_df_topk2"
                            | "gather_fwd_i32"
                    ),
                    "unexpected shared kernel {} ({})",
                    k.node,
                    k.guid
                );
                if k.guid == "gaudium_df_convb" {
                    // Block boundary scalar MUST be 8 so lane 1 row 0 never reads lane 0 row 7.
                    let blk = u32::from_le_bytes(k.params[8..12].try_into().unwrap());
                    assert_eq!(blk, 8);
                }
                continue;
            };
            let other_slab = s.lanes[1 - lane];
            let other_ext = if lane == 0 { &s1_ext } else { &s0_ext };
            for o in k.inputs.iter().chain(&k.outputs) {
                let sp = b.tensor(&o.name).unwrap();
                assert!(
                    !sp.overlaps(other_slab),
                    "lane {lane} kernel {} operand {} overlaps lane {} slab",
                    k.node,
                    o.name,
                    1 - lane
                );
                assert!(
                    !other_ext.iter().any(|e| sp.overlaps(*e)),
                    "lane {lane} kernel {} operand {} overlaps lane {} external input",
                    k.node,
                    o.name,
                    1 - lane
                );
            }
        }
        for prod in &p.products {
            let (slot, _) = parse_slot_prefix(&prod.node, BATCH_LANES).unwrap();
            let Some(lane) = slot else {
                // Shared products must be row-independent GEMMs (`Dense`, `Folded`, `Head`) reading only shared weights.
                assert!(matches!(
                    prod.form,
                    Form::Dense | Form::Folded { .. } | Form::Head
                ));
                let w = b.tensor(&prod.b).unwrap();
                assert!(!w.overlaps(s.lanes[0]) && !w.overlaps(s.lanes[1]));
                continue;
            };
            let other_slab = s.lanes[1 - lane];
            for name in [&prod.a, &prod.b, &prod.c] {
                let sp = b.tensor(name).unwrap();
                assert!(
                    !sp.overlaps(other_slab),
                    "lane {lane} product {} operand {name} overlaps lane {} slab",
                    prod.node,
                    1 - lane
                );
            }
        }

        // 2. Logical lane-taint propagation across the full graph:
        // Assign each tensor a 2-bit ownership mask (bit 0 = lane 0, bit 1 = lane 1,
        // `Partitioned` = lane 0 on first half rows / lane 1 on second half rows).
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum Ownership {
            SharedConst,
            Lane(usize),
            Partitioned, // rows 0..half belong exclusively to lane 0, half..2*half to lane 1
        }
        let mut owner = BTreeMap::<String, Ownership>::new();
        for name in p.weights.tensors().map(|(n, _)| n).chain(p.shared.keys().map(String::as_str)) {
            owner.insert(name.to_owned(), Ownership::SharedConst);
        }
        owner.insert("sp_depth".into(), Ownership::SharedConst);
        for i in 0..5 {
            owner.insert(tap_name(i), Ownership::Partitioned);
        }
        for name in p.inputs.keys() {
            if let Ok((Some(j), _)) = parse_slot_prefix(name, BATCH_LANES) {
                owner.insert(name.clone(), Ownership::Lane(j));
            }
        }
        for (name, &(j, _)) in p.lane_tensor_map() {
            owner.insert(name.clone(), Ownership::Lane(j));
        }

        for level in &p.levels {
            for node in level {
                if let Some(k) = p.kernels.iter().find(|k| k.node == *node) {
                    let (slot, _) = parse_slot_prefix(&k.node, BATCH_LANES).unwrap();
                    if let Some(lane) = slot {
                        for inp in &k.inputs {
                            let o = owner.get(&inp.name).copied().unwrap_or_else(|| {
                                // Split sub-views of a partitioned tensor belong strictly to their slot.
                                assert!(inp.name.starts_with(&format!("s{lane}_")), "{}", inp.name);
                                Ownership::Lane(lane)
                            });
                            assert!(
                                o == Ownership::SharedConst || o == Ownership::Lane(lane),
                                "lane {lane} kernel {} read cross-lane input {} ({o:?})",
                                k.node,
                                inp.name
                            );
                        }
                        for out in &k.outputs {
                            owner.insert(out.name.clone(), Ownership::Lane(lane));
                        }
                    } else {
                        for inp in &k.inputs {
                            let o = owner.get(&inp.name).copied().unwrap_or_else(|| {
                                // `blk_x0` is the exact disjoint concatenation of `s0_blk_x0` (Lane 0)
                                // and `s1_blk_x0` (Lane 1); `blk_cand_flat` is the reshape of `blk_cand_l`.
                                if inp.name == "blk_x0" {
                                    assert_eq!(owner["s0_blk_x0"], Ownership::Lane(0));
                                    assert_eq!(owner["s1_blk_x0"], Ownership::Lane(1));
                                    Ownership::Partitioned
                                } else if inp.name == "blk_cand_flat" {
                                    owner["blk_cand_l"]
                                } else {
                                    panic!("unexpected unowned shared kernel input {}", inp.name)
                                }
                            });
                            assert!(
                                matches!(o, Ownership::SharedConst | Ownership::Partitioned),
                                "shared kernel {} read single-lane tensor {} ({o:?})",
                                k.node,
                                inp.name
                            );
                        }
                        for out in &k.outputs {
                            owner.insert(out.name.clone(), Ownership::Partitioned);
                        }
                    }
                } else if let Some(prod) = p.products.iter().find(|x| x.node == *node) {
                    let (slot, _) = parse_slot_prefix(&prod.node, BATCH_LANES).unwrap();
                    if let Some(lane) = slot {
                        for name in [&prod.a, &prod.b] {
                            let o = owner[name];
                            assert!(
                                o == Ownership::SharedConst || o == Ownership::Lane(lane),
                                "lane {lane} product {} read cross-lane {name} ({o:?})",
                                prod.node
                            );
                        }
                        owner.insert(prod.c.clone(), Ownership::Lane(lane));
                    } else {
                        let a_names: Vec<&str> = match &prod.form {
                            Form::Folded { parts, .. } => parts.iter().map(String::as_str).collect(),
                            _ => vec![prod.a.as_str()],
                        };
                        for a in a_names {
                            let o = owner.get(a).copied().unwrap_or_else(|| {
                                // `blk_x0` / `D*_core_all` are exact disjoint concatenations of `s0_*` + `s1_*`.
                                assert!(
                                    a == "blk_x0" || a.ends_with("_core_all"),
                                    "unexpected unowned concat {a}"
                                );
                                Ownership::Partitioned
                            });
                            assert_eq!(o, Ownership::Partitioned, "shared product {} input {a}", prod.node);
                        }
                        assert_eq!(owner[&prod.b], Ownership::SharedConst);
                        match &prod.form {
                            Form::Folded { sums, .. } => {
                                for sum in sums {
                                    owner.insert(sum.clone(), Ownership::Partitioned);
                                }
                            }
                            _ => {
                                owner.insert(prod.c.clone(), Ownership::Partitioned);
                            }
                        }
                    }
                }
            }
            // Promote split sub-views after each level so downstream per-slot ops see `Lane(j)`.
            for name in p.scratch.keys() {
                if !owner.contains_key(name) {
                    if let Ok((Some(j), _)) = parse_slot_prefix(name, BATCH_LANES) {
                        owner.insert(name.clone(), Ownership::Lane(j));
                    }
                }
            }
        }
        // Final outputs are strictly lane-owned.
        assert_eq!(owner["s0_next_ids"], Ownership::Lane(0));
        assert_eq!(owner["s1_next_ids"], Ownership::Lane(1));
        assert_eq!(owner["s0_blk_drafts"], Ownership::Lane(0));
        assert_eq!(owner["s1_blk_drafts"], Ownership::Lane(1));
    }
}

#[test]
fn refuses_bad_batch_geometries_slots_and_overlapping_bindings() {
    let spec = spec_35b();
    let dc = cfg(DV, true);
    for bad in [
        BatchGeometry { lanes: 0, rows_per_lane: 4, lmax: DIRECT_LMAX },
        BatchGeometry { lanes: 3, rows_per_lane: 4, lmax: DIRECT_LMAX },
        BatchGeometry { lanes: 2, rows_per_lane: 2, lmax: DIRECT_LMAX },
        BatchGeometry { lanes: 2, rows_per_lane: 8, lmax: DIRECT_LMAX },
        BatchGeometry { lanes: 2, rows_per_lane: 32, lmax: DIRECT_LMAX },
        BatchGeometry { lanes: 2, rows_per_lane: 64, lmax: DIRECT_LMAX },
        BatchGeometry { lanes: 1, rows_per_lane: 1, lmax: DIRECT_LMAX },
        BatchGeometry { lanes: 1, rows_per_lane: 3, lmax: DIRECT_LMAX },
        BatchGeometry { lanes: 2, rows_per_lane: 4, lmax: 0 },
    ] {
        assert!(BatchedDraftPlan::build(&spec, &dc, bad).is_err(), "{bad:?}");
    }

    // Bad slot prefixes refused.
    assert!(parse_slot_prefix("s2_cursor", 2).is_err());
    assert!(parse_slot_prefix("s0_cursor", 1).is_err());
    assert_eq!(parse_slot_prefix("s0_cursor", 2).unwrap(), (Some(0), "cursor"));
    assert_eq!(parse_slot_prefix("s1_D4_kcache", 2).unwrap(), (Some(1), "D4_kcache"));
    assert_eq!(parse_slot_prefix("df_W_fc", 2).unwrap(), (None, "df_W_fc"));

    // Binding rejections: overlapping lanes, wrong lane count, misaligned, missing external.
    let p = b2_plan(DV, true);
    let s = site(&p, Layout::Whole);
    assert!(p.bind(s.weights, &s.lanes, s.scratch, Layout::Whole, &s.external).is_ok());
    assert!(p.bind(s.weights, &[s.lanes[0]], s.scratch, Layout::Whole, &s.external).is_err());
    assert!(p.bind(s.weights, &[s.lanes[0], s.lanes[0]], s.scratch, Layout::Whole, &s.external).is_err());
    assert!(p.bind(s.weights, &[s.lanes[0], s.weights.subspan(0, p.lane.bytes()).unwrap()], s.scratch, Layout::Whole, &s.external).is_err());
    let mut missing = s.external.clone();
    missing.remove("s1_cursor");
    assert!(p.bind(s.weights, &s.lanes, s.scratch, Layout::Whole, &missing).is_err());
    let mut dup_tap = s.external.clone();
    dup_tap.insert("df_tap_4".into(), s.external["df_tap_0"]);
    assert!(p.bind(s.weights, &s.lanes, s.scratch, Layout::Whole, &dup_tap).is_err());

    // `df_nofix` is never a shared weight.
    assert!(p.pack("df_nofix", &[0; 8]).is_err());
    assert!(p.pack("s0_D0_kcache", &[]).is_err());
}

struct Held(Arc<Vec<u8>>);
impl LazyRows for Held {
    fn rows_bf16(&self, _: u64, _: u64, _: &mut [u16]) {
        unreachable!()
    }
    fn mapped_bytes(&self) -> Option<&[u8]> {
        Some(&self.0)
    }
}

#[test]
fn shared_weight_stream_fills_weights_only_and_matches_single_lane_pack() {
    let spec = spec_35b();
    let (h, v) = (2048u64, 248_320u64);
    let mut store = SafetensorsStore::empty();
    let mut add = |name: &str, shape: Vec<u64>| {
        let n = shape.iter().product::<u64>() as usize;
        let bytes = Arc::new(vec![0u8; 2 * n]);
        store.add_lazy(name.into(), "BF16".into(), shape, Arc::new(Held(bytes)));
    };
    add("fc.weight", vec![h, 5 * h]);
    add("hidden_norm.weight", vec![h]);
    add("norm.weight", vec![h]);
    add("candidate_selector.hidden_projection.weight", vec![256, h]);
    add("candidate_selector.predecessor_codebook", vec![v, 256]);
    add("candidate_selector.successor_codebook", vec![v, 256]);
    for l in 0..5 {
        let lp = format!("layers.{l}.");
        for (name, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("self_attn.q_proj.weight", vec![2048, h]),
            ("self_attn.k_proj.weight", vec![256, h]),
            ("self_attn.v_proj.weight", vec![256, h]),
            ("self_attn.o_proj.weight", vec![h, 2048]),
            ("mlp.gate_proj.weight", vec![6144, h]),
            ("mlp.up_proj.weight", vec![6144, h]),
            ("mlp.down_proj.weight", vec![h, 6144]),
            ("attention_conv.kernel_projection.weight", vec![512, h]),
            ("mlp_conv.kernel_projection.weight", vec![512, h]),
            ("self_attn.q_norm.weight", vec![128]),
            ("self_attn.k_norm.weight", vec![128]),
            ("attention_conv.base_kernel", vec![2, 2, h]),
            ("mlp_conv.base_kernel", vec![2, 2, h]),
        ] {
            add(&format!("{lp}{name}"), shape);
        }
    }
    let ckpt = Checkpoint::with_test(
        DFlash2::for_test_store(drafter_cfg(), store),
        &spec,
        Options::direct().full_linear(),
    )
    .unwrap();
    let b2 = ckpt.plan_batched(&spec, BatchGeometry::b2_k3()).unwrap();
    let s1 = ckpt.plan(&spec, 4).unwrap();
    let site = site(&b2, Layout::Whole);
    let mut seen = BTreeSet::new();
    let loaded = ckpt
        .stream_shared(&b2, &spec, None, site.weights, |name, span, bytes| {
            assert_ne!(name, "df_nofix");
            assert!(site.weights.contains(span));
            assert!(!span.overlaps(site.lanes[0]) && !span.overlaps(site.lanes[1]));
            assert_eq!(span.bytes(), bytes.len() as u64);
            assert!(seen.insert(name.to_owned()));
            // Exact byte parity with single-lane packing for non-giant weights.
            if bytes.len() <= (1 << 20) {
                assert_eq!(bytes, ckpt.weight(&s1, &spec, name, None).unwrap().as_ref());
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(loaded.tensors, 93);
    assert_eq!(seen.len(), 93);
}

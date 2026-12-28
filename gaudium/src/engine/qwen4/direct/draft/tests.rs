use super::*;
use crate::engine::shared::kv::KV_CHUNK;
use crate::engine::qwen4::{
    direct::planner::DecodePlan,
    graphs,
    tests::{drafter_cfg, spec_35b},
};
use g2cf_exec::arena::{Arena, Span, SRAM_BYTES};

const LMAX: u64 = 4096;
const HBM: u64 = 0x1001_6000_0000_0000;
const DV: u64 = 98304;

fn cfg(nvd: u64, ring: bool) -> DFlash2Cfg {
    let mut dc = drafter_cfg();
    dc.nvd = nvd;
    dc.plan_context(LMAX, 64, ring);
    dc
}

fn plan(rows: u64, nvd: u64, ring: bool) -> DraftPlan {
    let geometry = Geometry { rows, lmax: LMAX };
    DraftPlan::build(&spec_35b(), &cfg(nvd, ring), geometry).unwrap()
}

type Tensors = Vec<(String, Element, Vec<u64>, bool)>;

/// Nodes of a graph from the node called `first`: kernel, operands and parameters.
fn section(g: &GraphBuilder, first: &str) -> Vec<(String, String, Tensors, Tensors, Vec<u8>)> {
    let nodes = g.node_io_views();
    let start = nodes.iter().position(|n| n.name == first).unwrap();
    let list = |ts: &[TensorView<'_>]| -> Tensors {
        ts.iter()
            .map(|t| {
                let element = Element::of(g.tensor_dtype(TensorId(t.id))).unwrap();
                // What the step hands over is persistent only when the drafter stands alone.
                let handed = t.name.starts_with("df_tap_") || HANDOFFS.contains(&t.name);
                let fixed = t.persistent && !handed;
                (t.name.to_owned(), element, t.dims.to_vec(), fixed)
            })
            .collect()
    };
    nodes
        .iter()
        .enumerate()
        .skip(start)
        .map(|(i, n)| {
            (
                n.guid.to_owned(),
                n.name.to_owned(),
                list(&n.inputs),
                list(&n.outputs),
                g.node_attributes(NodeId(i)).to_vec(),
            )
        })
        .collect()
}

struct Site {
    slab: Span,
    scratch: Span,
    external: BTreeMap<String, Span>,
}

/// The drafter's slab and the target's buffers in HBM, the scratch in SRAM.
fn site(p: &DraftPlan, layout: Layout) -> Site {
    let mut hbm = Arena::hbm(HBM, 8 << 30).unwrap();
    let slab = hbm.persistent(p.storage.bytes(), CACHE_LINE).unwrap();
    let external = p
        .inputs
        .iter()
        .chain(&p.shared)
        .map(|(name, &bytes)| (name.clone(), hbm.persistent(bytes, CACHE_LINE).unwrap()))
        .collect();
    let scratch = Arena::sram(SRAM_BYTES)
        .unwrap()
        .persistent(p.scratch_bytes(layout), CACHE_LINE)
        .unwrap();
    Site {
        slab,
        scratch,
        external,
    }
}

fn inside(outer: Span, (address, bytes): (u64, u64)) -> bool {
    address >= outer.address() && address + bytes <= outer.address() + outer.bytes()
}

#[test]
fn plans_the_drafter_section_of_the_speculative_recipe() {
    let spec = spec_35b();
    for (rows, nvd, ring) in [(2, 0, false), (4, 0, false), (8, 0, false), (4, DV, true)] {
        let dc = cfg(nvd, ring);
        let alone = graph(&spec, &dc, Geometry { rows, lmax: LMAX });
        let step = graphs::build_q4_spec_dflash2_step_graph(
            &spec,
            &dc,
            LMAX,
            LMAX / KV_CHUNK,
            rows,
            dc.block,
            &[],
        );
        let first = alone.node_io_views()[0].name.to_owned();
        let ours = section(&alone, &first);
        assert_eq!(ours, section(&step, &first), "rows {rows}");

        // Every node is a product, a kernel, a view or the folded concatenation.
        let p = plan(rows, nvd, ring);
        let folded = p
            .products
            .iter()
            .filter(|x| matches!(x.form, Form::Folded { .. }))
            .count();
        assert_eq!(folded, 1);
        assert_eq!(p.products.len() + p.kernels.len() + p.views, ours.len());
        assert_eq!(
            p.levels.iter().map(Vec::len).sum::<usize>(),
            ours.len() - p.views
        );
        let taps: Vec<String> = (0..5).map(tap_name).collect();
        let handed: Vec<&str> = p.inputs.keys().map(String::as_str).collect();
        let mut want: Vec<&str> = taps.iter().map(String::as_str).chain(HANDOFFS).collect();
        want.sort_unstable();
        assert_eq!(handed, want);
        assert_eq!(p.inputs["df_tap_0"], 2 * 2048 * rows);
        assert_eq!(p.inputs["sp_depth"], 4 * rows);
    }
}

#[test]
fn footprint_of_one_lane_at_4096_positions() {
    // rows, draft vocabulary, rings: scratch reused, scratch whole.
    let cases = [
        (2, 0, false, 4_186_240, 25_386_880),
        (4, 0, false, 4_202_624, 25_495_424),
        (8, 0, false, 4_300_928, 25_712_512),
        (2, DV, true, 2_080_896, 16_596_864),
        (4, DV, true, 2_097_280, 16_705_408),
        (8, DV, true, 2_261_120, 16_922_496),
    ];
    for (rows, nvd, ring, peak, total) in cases {
        let p = plan(rows, nvd, ring);
        let s = site(&p, Layout::Whole);
        let b = p
            .bind(s.slab, s.scratch, Layout::Whole, &s.external)
            .unwrap();
        // Products and MME activations per engine, by form.
        let mut forms = BTreeMap::<&str, (usize, u32)>::new();
        for (product, bound) in b.products().unwrap() {
            let form = match product.form {
                Form::Dense => "dense",
                Form::Head => "head",
                Form::Folded { .. } => "folded",
                Form::Scores => "scores",
                Form::Mix => "mix",
            };
            let e = forms.entry(form).or_default();
            e.0 += 1;
            e.1 += bound.tiles();
        }
        let mut programs = BTreeMap::<&str, usize>::new();
        for k in &p.kernels {
            *programs.entry(k.guid.as_str()).or_default() += 1;
        }
        let read: u64 = p.products.iter().map(Product::weight_bytes).sum();
        let own = (p.storage.weights, p.storage.caches, p.storage.state);
        assert_eq!((p.scratch_peak, p.scratch_total), (peak, total));
        assert_eq!(forms["folded"], (1, 5));
        assert_eq!((forms["scores"], forms["mix"]), ((10, 20), (10, 20)));
        assert_eq!(programs[FOLD_SUM], 1);
        assert_eq!(programs["gaudium_df_conv"], 20);
        assert_eq!(programs["cast_bf16_to_f32"], 10);
        assert_eq!(programs["rms_norm_fwd_bf16"], 12);
        if nvd == 0 {
            assert_eq!((forms["dense"], forms["head"]), ((56, 71), (1, 61)));
            assert_eq!((p.levels.len(), p.kernels.len(), p.views), (129, 95, 0));
            assert_eq!(programs.len(), 18);
            assert_eq!(own, (794_940_544, 20_971_520, 655_616));
            assert_eq!(read, 1_585_053_696);
        } else {
            assert_eq!(forms["dense"], (57, 95));
            assert_eq!((p.levels.len(), p.kernels.len(), p.views), (130, 96, 2));
            assert_eq!(programs.len(), 19);
            assert_eq!(own, (1_197_986_816, 12_451_840, 656_256));
            assert_eq!(read, 962_068_480);
        }
        assert!(p.storage.tensors().map(|(_, bytes)| bytes).sum::<u64>() <= p.storage.bytes());
        // One slab serves every width: only the scratch and the handoffs differ.
        assert_eq!(p.storage, plan(4, nvd, ring).storage);
    }
}

#[test]
fn the_long_context_projection_is_folded_over_the_taps() {
    for rows in WIDTHS {
        let p = plan(rows, 0, false);
        let fc = p.products.iter().find(|x| x.b == "df_W_fc").unwrap();
        let Form::Folded { parts, sums } = &fc.form else {
            panic!("{fc:?}");
        };
        assert_eq!((fc.m, fc.k, fc.n, fc.batch), (rows as u32, 2048, 2048, 1));
        assert_eq!(parts, &(0..5).map(tap_name).collect::<Vec<_>>());
        assert_eq!(sums.len(), 5);
        // The concatenation is not materialised. Its parts are summed once.
        assert!(!p.scratch.contains_key(&fc.a));
        let sum = p.kernels.iter().find(|k| k.guid == FOLD_SUM).unwrap();
        assert_eq!(
            sum.inputs.iter().map(|o| &o.name).collect::<Vec<_>>(),
            sums.iter().collect::<Vec<_>>()
        );
        assert!(sum
            .inputs
            .iter()
            .all(|o| o.element == Element::F32 && o.dims == [2048, rows]));
        assert_eq!(sum.outputs.len(), 1);
        assert_eq!(
            (&sum.outputs[0].name, sum.outputs[0].element),
            (&fc.c, Element::Bf16)
        );
        let level = |node: &str| {
            p.levels
                .iter()
                .position(|l| l.iter().any(|n| n == node))
                .unwrap()
        };
        assert!(level(&fc.node) < level(&sum.node));
        for name in sums {
            let a = p.scratch[name];
            assert_eq!(
                (a.bytes, a.first, a.last),
                (4 * 2048 * rows, level(&fc.node), level(&sum.node))
            );
        }

        let s = site(&p, Layout::Reused);
        let b = p
            .bind(s.slab, s.scratch, Layout::Reused, &s.external)
            .unwrap();
        let Bound::Fp32(plans) = b.product(fc).unwrap() else {
            panic!()
        };
        let bank = b.tensor("df_W_fc").unwrap();
        assert_eq!(bank.bytes(), 2 * 10240 * 2048);
        for (i, plan) in plans.iter().enumerate() {
            let [a, w, c] = plan.matrix_spans();
            let tap = s.external[&tap_name(i)];
            assert_eq!(a, (tap.address(), tap.bytes()));
            assert_eq!(
                w,
                (bank.address() + i as u64 * 2 * 2048 * 2048, 2 * 2048 * 2048)
            );
            let part = b.tensor(&sums[i]).unwrap();
            assert_eq!(c, (part.address(), part.bytes()));
            assert_eq!(plan.dimensions(), [rows as u32, 2048, 2048]);
            assert_eq!(plan.tile_count(), if rows == 64 { 2 } else { 1 });
        }
    }
}

#[test]
fn the_readout_reads_the_targets_bank_block_by_block() {
    let target = DecodePlan::build(&spec_35b()).unwrap();
    let blocks: Vec<(u64, u64)> = target
        .tiles
        .iter()
        .filter(|t| t.node == "logits_gemm")
        .map(|t| (t.column, t.output.bytes() / 2))
        .collect();
    assert_eq!(blocks.len(), 61);

    let p = plan(4, 0, false);
    assert_eq!(p.shared.keys().collect::<Vec<_>>(), ["W_lm", "embed_table"]);
    assert_eq!(p.shared["W_lm"], 2 * 2048 * 248320);
    assert!(p.storage.tensors().all(|(name, _)| name != "W_lm"));
    let head = p.products.iter().find(|x| x.form == Form::Head).unwrap();
    let s = site(&p, Layout::Reused);
    let b = p
        .bind(s.slab, s.scratch, Layout::Reused, &s.external)
        .unwrap();
    let Bound::Bf16(plans) = b.product(head).unwrap() else {
        panic!()
    };
    let (bank, a, c) = (
        s.external["W_lm"],
        b.tensor(&head.a).unwrap(),
        b.tensor(&head.c).unwrap(),
    );
    let ours: Vec<(u64, u64)> = plans
        .iter()
        .map(|g| {
            let [_, k, n] = g.dimensions();
            let [x, w, y] = g.matrix_spans();
            let column = (w.0 - bank.address()) / (2 * u64::from(k));
            assert_eq!(x, (a.address(), a.bytes()));
            assert_eq!(w.1, 2 * u64::from(k) * u64::from(n));
            assert_eq!(y.0, c.address() + 2 * column);
            assert!(inside(c, y));
            assert_eq!(g.row_strides(), [k, n, 248320]);
            (column, u64::from(n))
        })
        .collect();
    assert_eq!(ours, blocks);

    // A draft vocabulary has its own bank and reads nothing of the target's readout.
    let p = plan(4, DV, true);
    assert_eq!(p.shared.keys().collect::<Vec<_>>(), ["embed_table"]);
    assert!(p.products.iter().all(|x| x.form != Form::Head));
    let read = p.products.iter().find(|x| x.b == dflash2::DV_HEAD).unwrap();
    assert_eq!(
        (&read.form, read.k, u64::from(read.n)),
        (&Form::Dense, 2048, DV)
    );
    assert!(p.aliases.values().all(|owner| owner == "blk_cand"));
    assert!(!p.aliases.is_empty());
}

#[test]
fn every_product_binds_to_checked_plans_in_both_layouts() {
    for (rows, nvd, ring) in [(2, 0, false), (4, DV, true), (8, 0, false), (8, DV, true)] {
        let p = plan(rows, nvd, ring);
        let level: BTreeMap<&str, usize> = p
            .levels
            .iter()
            .enumerate()
            .flat_map(|(i, l)| l.iter().map(move |n| (n.as_str(), i)))
            .collect();
        // Tensors alive together never share bytes.
        let blocks: Vec<&Allocation> = p.scratch.values().collect();
        for (i, a) in blocks.iter().enumerate() {
            assert!(a.offset % CACHE_LINE == 0 && a.slot % CACHE_LINE == 0);
            assert!(a.offset + a.bytes <= p.scratch_peak && a.slot + a.bytes <= p.scratch_total);
            for b in &blocks[..i] {
                if a.slot == b.slot {
                    assert_eq!((a.offset, a.first, a.last), (b.offset, b.first, b.last));
                    continue;
                }
                assert!(a.slot + a.bytes <= b.slot || b.slot + b.bytes <= a.slot);
                if a.first <= b.last && b.first <= a.last {
                    assert!(a.offset + a.bytes <= b.offset || b.offset + b.bytes <= a.offset);
                }
            }
        }
        assert!(p.scratch_peak <= p.scratch_total && p.scratch_total <= SRAM_BYTES);
        let alive = |name: &str, node: &str| {
            p.scratch
                .get(name)
                .is_none_or(|a| (a.first..=a.last).contains(&level[node]))
        };
        for k in &p.kernels {
            assert!(k
                .inputs
                .iter()
                .chain(&k.outputs)
                .all(|o| alive(&o.name, &k.node)));
        }

        for layout in [Layout::Reused, Layout::Whole] {
            let s = site(&p, layout);
            let b = p.bind(s.slab, s.scratch, layout, &s.external).unwrap();
            assert_eq!(b.layout(), layout);
            // Every operand of every kernel has bytes of its declared size.
            for k in &p.kernels {
                for o in k.inputs.iter().chain(&k.outputs) {
                    let bytes = o.dims.iter().product::<u64>() * o.element.bytes();
                    assert_eq!(b.tensor(&o.name).unwrap().bytes(), bytes, "{}", o.name);
                }
            }
            let products = b.products().unwrap();
            assert_eq!(products.len(), p.products.len());
            for (product, bound) in products {
                let names: Vec<&String> = match &product.form {
                    Form::Folded { parts, sums } => parts.iter().chain(sums).collect(),
                    _ => vec![&product.a, &product.c],
                };
                assert!(names.iter().all(|n| alive(n, &product.node)));
                let planes = match (&product.form, &bound) {
                    (Form::Dense, Bound::Bf16(g)) => g.len() == 1,
                    (Form::Head, Bound::Bf16(g)) => g.len() == 61,
                    (Form::Folded { .. }, Bound::Fp32(g)) => g.len() == 5,
                    (Form::Scores, Bound::Fp32(g)) => g.len() == 2,
                    (Form::Mix, Bound::Bf16(g)) => g.len() == 2,
                    _ => false,
                };
                assert!(planes, "{product:?}");
                let weight = b.tensor(&product.b).unwrap();
                for [_, w, c] in bound.spans() {
                    assert!(inside(weight, w) && inside(s.scratch, c), "{product:?}");
                }
            }
        }
    }
}

#[test]
fn weights_are_packed_for_the_products_that_read_them() {
    let p = plan(4, 0, false);
    let bf16 = |n: usize, k: usize| -> Vec<u8> {
        (0..n * k)
            .flat_map(|i| ((i / k * 31 + i % k * 7) as u16 | 0x8000).to_le_bytes())
            .collect()
    };
    let at = |bytes: &[u8], i: usize| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);

    // N rows of K become K rows of N.
    let (n, k) = (256, 2048);
    let source = bf16(n, k);
    let packed = p.pack("D0_W_k", &source).unwrap();
    assert_eq!(packed.len(), source.len());
    for (row, column) in [(0, 0), (1, 0), (0, 1), (255, 2047), (17, 1033)] {
        assert_eq!(at(&packed, column * n + row), at(&source, row * k + column));
    }

    // Part i of the folded projection is rows i * 2048.. of its bank.
    let (n, k) = (2048, 10240);
    let source = bf16(n, k);
    let packed = p.pack("df_W_fc", &source).unwrap();
    for (part, row, column) in [(0, 0, 0), (1, 5, 9), (4, 2047, 2047), (3, 100, 0)] {
        let block = &packed[part * 2 * 2048 * 2048..];
        assert_eq!(
            at(block, column * n + row),
            at(&source, row * k + part * 2048 + column)
        );
    }
    let mut seen = vec![0u32; 1 << 16];
    source
        .chunks_exact(2)
        .for_each(|x| seen[at(x, 0) as usize] += 1);
    packed
        .chunks_exact(2)
        .for_each(|x| seen[at(x, 0) as usize] -= 1);
    assert!(seen.iter().all(|&count| count == 0));

    // Everything a product reads is reordered, everything else is not.
    let reordered: Vec<&str> = p.matrices().collect();
    assert_eq!(reordered.len(), 2 + 5 * 9);
    for (name, bytes) in p.storage.tensors() {
        let weight = p.weights().any(|(w, ..)| w == name);
        assert_eq!(p.pack(name, &vec![0; bytes as usize]).is_ok(), weight);
        if weight && !reordered.contains(&name) {
            let source = vec![1; bytes as usize];
            assert!(matches!(
                p.pack(name, &source).unwrap(),
                std::borrow::Cow::Borrowed(_)
            ));
        }
    }
    // The draft vocabulary's readout is the drafter's own bank, its ids are not a matrix.
    let dv = plan(4, DV, true);
    assert!(dv.matrices().any(|name| name == dflash2::DV_HEAD));
    assert!(dv.pack(dflash2::DV_IDS, &vec![0; 4 * DV as usize]).is_ok());
    assert!(p.pack("D0_W_k", &source[..2 * 256 * 2048 - 2]).is_err());
    assert!(p.pack("W_lm", &[]).is_err());
    assert!(p.pack("D0_kcache", &[]).is_err());
    assert!(p.pack("missing", &[]).is_err());
}

#[test]
fn refuses_what_it_does_not_cover() {
    let spec = spec_35b();
    let g = Geometry {
        rows: 4,
        lmax: LMAX,
    };
    let build = |spec: &ModelSpec, dc: &DFlash2Cfg, g| DraftPlan::build(spec, dc, g);
    for rows in [0, 1, 3, 5, 17] {
        assert!(build(&spec, &cfg(0, false), Geometry { rows, lmax: LMAX }).is_err());
    }
    // FP8 target layers keep the BF16 drafter; an FP8 head does not.
    let base = build(&spec, &cfg(0, false), g).unwrap();
    let mut other = spec.clone();
    other.fp8_weights = true;
    other.fp8_moe_experts = true;
    assert!(build(&other, &cfg(0, false), g).unwrap() == base);
    let mut other = spec.clone();
    other.lm_head = LmHeadPrecision::Fp8;
    assert!(build(&other, &cfg(0, false), g).is_err());

    let change = |f: &dyn Fn(&mut DFlash2Cfg)| {
        let mut dc = cfg(0, false);
        f(&mut dc);
        build(&spec, &dc, g)
    };
    assert!(change(&|dc| dc.lookup.rows = 2).is_err());
    assert!(change(&|dc| dc.is_causal = false).is_err());
    assert!(change(&|dc| dc.nl = 4).is_err());
    assert!(change(&|dc| dc.n_kv_heads = 4).is_err());
    assert!(change(&|dc| dc.taps.truncate(4)).is_err());
    assert!(change(&|dc| dc.nvd = 100).is_err());
    assert!(change(&|dc| dc.nvd = 248320).is_err());
    assert!(change(&|dc| dc.nvd = DV).is_ok());

    // Linear caches end where one reduction ends. Rings do not grow with the context.
    let long = |lmax, ring| {
        let mut dc = drafter_cfg();
        dc.plan_context(lmax, 64, ring);
        build(&spec, &dc, Geometry { rows: 4, lmax })
    };
    assert!(long(8192, false).is_ok());
    assert!(long(16384, false).is_err());
    let ring = long(16384, true).unwrap();
    assert_eq!(ring.storage.caches, plan(4, 0, true).storage.caches);
    assert!(long(0, false).is_err());
}

#[test]
fn refuses_buffers_that_differ_from_the_plan() {
    let p = plan(4, 0, false);
    let layout = Layout::Reused;
    let s = site(&p, layout);
    let bind = |slab, scratch, layout, external: &BTreeMap<String, Span>| {
        p.bind(slab, scratch, layout, external).map(|_| ())
    };
    bind(s.slab, s.scratch, layout, &s.external).unwrap();
    let cut = |x: Span, offset, less| x.subspan(offset, x.bytes() - offset - less).unwrap();

    assert!(bind(cut(s.slab, 0, 128), s.scratch, layout, &s.external).is_err());
    assert!(bind(cut(s.slab, 2, 0), s.scratch, layout, &s.external).is_err());
    assert!(bind(s.slab, cut(s.scratch, 0, 128), layout, &s.external).is_err());
    assert!(bind(s.slab, s.scratch, Layout::Whole, &s.external).is_err());

    let mut missing = s.external.clone();
    missing.remove("cursor");
    assert!(bind(s.slab, s.scratch, layout, &missing).is_err());
    let mut extra = s.external.clone();
    extra.insert("other".into(), s.external["cursor"]);
    assert!(bind(s.slab, s.scratch, layout, &extra).is_err());
    let mut renamed = missing.clone();
    renamed.insert("other".into(), s.external["cursor"]);
    assert!(bind(s.slab, s.scratch, layout, &renamed).is_err());
    let mut short = s.external.clone();
    short.insert("df_tap_3".into(), cut(s.external["df_tap_3"], 0, 2));
    assert!(bind(s.slab, s.scratch, layout, &short).is_err());
    let mut shared = s.external.clone();
    shared.insert("df_tap_3".into(), s.external["df_tap_2"]);
    assert!(bind(s.slab, s.scratch, layout, &shared).is_err());
    let mut inside_slab = s.external.clone();
    inside_slab.insert("cursor".into(), s.slab.subspan(0, 4).unwrap());
    assert!(bind(s.slab, s.scratch, layout, &inside_slab).is_err());

    let b = p.bind(s.slab, s.scratch, layout, &s.external).unwrap();
    assert!(b.tensor("ctx_cat").is_err());
    // A product stores into the scratch only, whatever its operands name.
    let q = p.products.iter().find(|x| x.b == "D0_W_q").unwrap();
    assert_eq!((q.m, q.k, q.n), (8, 2048, 2048));
    b.product(q).unwrap();
    let wrong = Product {
        b: "D0_W_k".into(),
        n: 256,
        c: "df_w_hn".into(),
        ..q.clone()
    };
    assert_eq!(b.tensor(&wrong.c).unwrap().bytes(), 2 * 8 * 256);
    assert!(b.product(&wrong).is_err());
    let mut wrong = p
        .products
        .iter()
        .find(|x| x.form == Form::Mix)
        .unwrap()
        .clone();
    wrong.m += 1;
    assert!(b.product(&wrong).is_err());
}

#[test]
fn lanes_that_draft_together_read_the_weights_once() {
    for (rows, of) in [(2, 2), (4, 2), (2, 4), (4, 4), (4, 8)] {
        let p = plan(rows, DV, true);
        let mut hbm = Arena::hbm(HBM, 16 << 30).unwrap();
        let mut at = |bytes: u64| hbm.persistent(bytes, CACHE_LINE).unwrap();
        let (weights, embed) = (at(p.storage.weights), at(p.shared["embed_table"]));
        let (scratch, taps) = (at(of * p.scratch_bytes(Layout::Whole)), at(of * 5 * 4096 * rows));
        let lanes: Vec<Bindings<'_>> = (0..of)
            .map(|lane| {
                let seat = Seat { lane, of };
                let external = p.inputs.iter().chain(&p.shared).map(|(name, &bytes)| {
                    let tap = (0..5).find(|&i| *name == tap_name(i));
                    let span = match tap {
                        Some(i) => taps.subspan(seat.place(i as u64 * bytes, bytes), bytes).unwrap(),
                        None if name == "embed_table" => embed,
                        None => at(bytes),
                    };
                    (name.clone(), span)
                });
                let external = external.collect();
                p.bind_own(weights, at(p.storage.own()), scratch, seat, Layout::Whole, &external).unwrap()
            })
            .collect();
        // No two tensors of the lanes share bytes.
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for lane in &lanes {
            let mut own: Vec<_> = p.scratch.keys().map(|n| lane.tensor(n).unwrap()).map(|s| (s.address(), s.bytes())).collect();
            own.sort_unstable();
            own.dedup();
            spans.extend(own);
        }
        spans.sort_unstable();
        assert!(spans.windows(2).all(|w| w[0].0 + w[0].1 <= w[1].0), "{rows} rows of {of} lanes");
        for product in &p.products {
            let all = joined(product, &lanes, taps).unwrap();
            if matches!(product.form, Form::Scores | Form::Mix) {
                assert_eq!(all, None, "the keys and values are a lane's own");
                continue;
            }
            // The rows of every lane lie where that lane's own product has them, the weights are one copy.
            let all = all.unwrap_or_else(|| panic!("{} is not shared", product.node)).spans();
            for (l, lane) in (0..).zip(&lanes) {
                let alone = lane.product(product).unwrap().spans();
                assert_eq!(alone.len(), all.len());
                for ([a, w, c], [aa, ww, cc]) in alone.iter().zip(&all) {
                    assert_eq!((w, a.0, c.0), (ww, aa.0 + l * a.1, cc.0 + l * c.1));
                    assert_eq!((aa.1, cc.1), (of * a.1, of * c.1));
                }
            }
        }
        assert!(p.bind_own(weights, at(p.storage.own()), scratch, Seat { lane: of, of }, Layout::Whole, &BTreeMap::new()).is_err());
    }
}

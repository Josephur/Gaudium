use super::*;
use crate::engine::qwen4::{
    direct::{
        draft::{DraftPlan, Layout},
        experts,
    },
    tests::{drafter_cfg, spec_35b},
};
use g2cf_exec::{
    arena::{Arena, Span, SRAM_BYTES},
    tpc::{Cache, KERNEL_BYTES},
};
use std::{collections::BTreeMap, path::PathBuf};

const HBM: u64 = 0x1001_6000_0000_0000;
const DV: u64 = 98304;
/// Verify rows, rows of the draft vocabulary, rings.
const STEPS: [(u64, u64, bool); 6] = [
    (2, 0, false),
    (4, 0, false),
    (8, 0, false),
    (2, DV, true),
    (4, DV, true),
    (8, DV, true),
];
/// Objects that read the special-function tables.
const LOOKUP: [&str; 5] = [ATTN_PREP.0, CTX.0, CTX_RING.0, SOFTMAX.0, SOFTMAX_RING.0];

fn plan(rows: u64, nvd: u64, ring: bool) -> DraftPlan {
    let mut dc = drafter_cfg();
    dc.nvd = nvd;
    dc.plan_context(POSITIONS, 64, ring);
    let geometry = Geometry {
        rows,
        lmax: POSITIONS,
    };
    DraftPlan::build(&spec_35b(), &dc, geometry).unwrap()
}

struct Launch<'a> {
    kernel: &'a Kernel,
    program: Program,
    args: Vec<Tensor>,
}

/// Every custom launch of a plan on its own buffers: the drafter's slab
/// and the step's and target's tensors in HBM, the scratch in SRAM.
fn launches(p: &DraftPlan, layout: Layout) -> (Vec<Span>, Vec<Launch<'_>>) {
    let mut hbm = Arena::hbm(HBM, 8 << 30).unwrap();
    let slab = hbm.persistent(p.storage.bytes(), CACHE_LINE).unwrap();
    let external: BTreeMap<String, Span> = p
        .inputs
        .iter()
        .chain(&p.shared)
        .map(|(name, &bytes)| (name.clone(), hbm.persistent(bytes, CACHE_LINE).unwrap()))
        .collect();
    let scratch = Arena::sram(SRAM_BYTES)
        .unwrap()
        .persistent(p.scratch_bytes(layout), CACHE_LINE)
        .unwrap();
    let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
    let b = p.bind(slab, scratch, layout, &external).unwrap();
    let mut out = vec![];
    for kernel in &p.kernels {
        let program = contract(kernel, p.geometry).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            program.is_some(),
            is_custom(&kernel.guid),
            "{}",
            kernel.node
        );
        let Some(program) = program else { continue };
        let args = kernel
            .inputs
            .iter()
            .chain(&kernel.outputs)
            .map(|t| {
                let dims: Vec<u32> = t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
                Tensor::dense(b.tensor(&t.name).unwrap(), &dims).unwrap()
            })
            .collect();
        out.push(Launch {
            kernel,
            program,
            args,
        });
    }
    let mut owned = vec![slab, scratch, code];
    owned.extend(external.values());
    (owned, out)
}

fn pinned(k: &Kernel, rows: u64) -> Pinned {
    select(k, &glue(k).unwrap(), rows).unwrap().0
}

#[test]
fn long_rings_require_both_padded_rotations_at_the_exact_context() {
    for limit in [8192, 12288, 262144, 1048576] {
        let mut dc = drafter_cfg();
        dc.nvd = DV;
        dc.plan_context(limit, 64, true);
        let geometry = Geometry { rows: 8, lmax: limit };
        let p = DraftPlan::build(&spec_35b(), &dc, geometry).unwrap();
        let (_, views) = launches(&p, Layout::Whole);
        let mut seen = 0;
        for mut v in views {
            let pr = v.program;
            let validate = |args: &[Tensor]| (pr.spec.validate)(args, pr.scalars, &pr.space);
            validate(&v.args).unwrap();
            let Some(slot) = pinned(v.kernel, 8).rotary() else { continue };
            seen += 1;
            assert!(contract(v.kernel, Geometry { rows: 8, lmax: POSITIONS }).is_err());
            let first = v.args[slot];
            assert_eq!(first.buffer.bytes(), (limit + 256) * 128 * 4);
            v.args[slot] = Tensor::dense(first.buffer.subspan(0, 4352 * 128 * 4).unwrap(), &[128, 4352]).unwrap();
            assert!(validate(&v.args).is_err());
        }
        assert!(seen >= 2);
    }
}

#[test]
fn every_custom_launch_of_the_actual_plans_binds_to_its_pinned_program() {
    for (rows, nvd, ring) in STEPS {
        let p = plan(rows, nvd, ring);
        for layout in [Layout::Reused, Layout::Whole] {
            let (_, all) = launches(&p, layout);
            let mut count = BTreeMap::<&str, usize>::new();
            for l in &all {
                *count.entry(l.kernel.guid.as_str()).or_default() += 1;
                let Program {
                    spec,
                    scalars,
                    space,
                    ..
                } = l.program;
                assert_eq!(spec.scalar_words, scalars.len());
                assert_eq!(spec.operands.len(), l.args.len());
                (spec.validate)(&l.args, scalars, &space)
                    .unwrap_or_else(|e| panic!("{}: {e}", l.kernel.node));
                // The SDK refuses a launch whose store shares bytes with another operand.
                let inputs = l.kernel.inputs.len();
                for (i, a) in l.args.iter().enumerate() {
                    for (j, b) in l.args.iter().enumerate().skip(inputs) {
                        assert!(i == j || !a.buffer.overlaps(b.buffer), "{}", l.kernel.node);
                    }
                }
            }
            let (ctx, softmax) = if ring {
                ("gaudium_ds_ctxr", "gaudium_ds_softr")
            } else {
                ("gaudium_df_ctx", "gaudium_ds_softmax")
            };
            let want = BTreeMap::from([
                (ctx, 5),
                (softmax, 5),
                ("gaudium_df_attn_prep", 5),
                ("gaudium_df_conv", 20),
                ("gaudium_df_ids", 1),
                ("gaudium_df_next", 1),
                ("gaudium_df_post", 5),
                ("gaudium_df_score", 1),
                ("gaudium_df_topk1", 1),
                ("gaudium_df_topk2", 1),
                ("gaudium_df_walk", 1),
            ]);
            assert_eq!(count, want, "rows {rows}");
            assert_eq!(all.len(), 46);
        }
    }
}

#[test]
fn objects_scalars_and_partitions_of_a_four_row_step() {
    // Object, scalar words, index-space points, points per core.
    type Row = (&'static str, Vec<u32>, u32, u32);
    let table = |nvd, ring| {
        let p = plan(4, nvd, ring);
        let (_, all) = launches(&p, Layout::Reused);
        let mut rows = BTreeMap::<String, Vec<Row>>::new();
        for l in all {
            let s = l.program.space;
            assert_eq!((s.base, s.first_tpc), ([0; 5], 0));
            assert_eq!((&s.grid[1..], &s.box_size[1..]), (&[1; 4][..], &[1; 4][..]));
            let row = (
                l.program.file,
                l.program.scalars.to_vec(),
                s.grid[0],
                s.box_size[0],
            );
            let seen = rows.entry(l.kernel.guid.clone()).or_default();
            if !seen.contains(&row) {
                seen.push(row);
            }
        }
        rows
    };
    let one = |row: Row| vec![row];
    let mut want = BTreeMap::from([
        (
            "gaudium_df_conv".to_owned(),
            vec![
                ("df_conv_gaudi2.o", vec![8, 0, 128], 16, 1),
                ("df_conv_gaudi2.o", vec![8, 256, 128], 16, 1),
            ],
        ),
        (
            "gaudium_df_attn_prep".to_owned(),
            one(("df_attn_prep_g2q8_gaudi2.o", vec![8], 18, 1)),
        ),
        (
            "gaudium_df_post".to_owned(),
            one(("df_post_g2q8_gaudi2.o", vec![8], 16, 1)),
        ),
        (
            "gaudium_df_topk2".to_owned(),
            one(("df_topk2_gaudi2.o", vec![32], 8, 1)),
        ),
        (
            "gaudium_df_score".to_owned(),
            one(("df_score_gaudi2.o", vec![], 7, 1)),
        ),
        (
            "gaudium_df_walk".to_owned(),
            one(("df_walk_gaudi2.o", vec![], 1, 1)),
        ),
        (
            "gaudium_df_ids".to_owned(),
            one(("df_ids_gaudi2.o", vec![248077], 1, 1)),
        ),
        (
            "gaudium_df_next".to_owned(),
            one(("df_next_gaudi2.o", vec![7], 1, 1)),
        ),
    ]);
    let mut linear = want.clone();
    linear.extend([
        (
            "gaudium_df_ctx".to_owned(),
            one(("df_ctx_gaudi2.o", vec![4], 2, 1)),
        ),
        (
            "gaudium_ds_softmax".to_owned(),
            one(("ds_softmax_gaudi2.o", vec![8, 4096, 2048], 128, 8)),
        ),
        (
            "gaudium_df_topk1".to_owned(),
            one(("df_topk1_gaudi2.o", vec![32, 1940], 256, 16)),
        ),
    ]);
    assert_eq!(table(0, false), linear);
    want.extend([
        (
            "gaudium_ds_ctxr".to_owned(),
            one(("ds_ctxr_gaudi2.o", vec![4, 2432], 2, 1)),
        ),
        (
            "gaudium_ds_softr".to_owned(),
            one(("ds_softr_gaudi2.o", vec![8, 2432, 2048], 128, 8)),
        ),
        (
            "gaudium_df_topk1".to_owned(),
            one(("df_topk1_gaudi2.o", vec![32, 768], 256, 16)),
        ),
    ]);
    assert_eq!(table(DV, true), want);
}

#[test]
fn a_program_accepts_only_its_own_views_scalars_and_partition() {
    for (rows, nvd, ring) in [(2, 0, false), (4, DV, true)] {
        let p = plan(rows, nvd, ring);
        let (_, all) = launches(&p, Layout::Whole);
        let mut seen = vec![];
        for l in all {
            let Program {
                spec,
                scalars,
                space,
                ..
            } = l.program;
            if seen.contains(&(l.kernel.guid.clone(), scalars)) {
                continue;
            }
            seen.push((l.kernel.guid.clone(), scalars));
            let check = spec.validate;
            let args = &l.args;
            assert!(check(&args[1..], scalars, &space).is_err());
            let mut wrong = scalars.to_vec();
            wrong.push(0);
            assert!(check(args, &wrong, &space).is_err());
            for i in 0..scalars.len() {
                let mut wrong = scalars.to_vec();
                wrong[i] ^= 1;
                assert!(check(args, &wrong, &space).is_err());
            }
            for change in [
                |s: &mut IndexSpace| s.base[0] = 1,
                |s: &mut IndexSpace| s.grid[0] += 1,
                |s: &mut IndexSpace| s.box_size[0] += 1,
                |s: &mut IndexSpace| s.grid[1] = 2,
                |s: &mut IndexSpace| s.first_tpc = 1,
            ] {
                let mut other = space;
                change(&mut other);
                assert!(check(args, scalars, &other).is_err());
            }
            for (i, arg) in args.iter().enumerate() {
                let mut bad = args.clone();
                bad[i].stride[0] = 2;
                assert!(check(&bad, scalars, &space).is_err());
                bad[i] = *arg;
                bad[i].size[1] += 1;
                assert!(check(&bad, scalars, &space).is_err());
                bad[i] = *arg;
                let bytes = arg.buffer.bytes();
                bad[i].buffer = arg.buffer.subspan(0, bytes - 1).unwrap();
                assert!(check(&bad, scalars, &space).is_err());
                bad[i].buffer = Arena::hbm(HBM + (16 << 30) + 4, bytes).unwrap().backing();
                assert!(check(&bad, scalars, &space).is_err());
            }
        }
        assert_eq!(seen.len(), 12);
    }
}

#[test]
fn refuses_every_node_that_differs_from_its_pinned_launch() {
    let g = |rows| Geometry {
        rows,
        lmax: POSITIONS,
    };
    for (rows, nvd, ring) in [(4, 0, false), (4, DV, true)] {
        let p = plan(rows, nvd, ring);
        let mut custom = 0;
        for k in &p.kernels {
            if !is_custom(&k.guid) {
                // Stock programs and the folded sum belong to other contracts.
                assert!(contract(k, g(rows)).unwrap().is_none());
                assert!(contract(k, g(3)).unwrap().is_none());
                continue;
            }
            custom += 1;
            assert!(contract(k, g(rows)).unwrap().is_some());
            for geometry in [
                g(1),
                g(3),
                g(16),
                Geometry { rows, lmax: 8193 },
                Geometry { rows, lmax: 1_052_672 },
                Geometry { rows, lmax: 0 },
            ] {
                assert!(contract(k, geometry).is_err(), "{}", k.node);
            }
            // The verify width is part of the context pass and the id programs.
            let per_width = matches!(
                k.guid.as_str(),
                "gaudium_df_ctx" | "gaudium_ds_ctxr" | "gaudium_df_ids" | "gaudium_df_next"
            );
            for other in [2, 8] {
                assert_eq!(contract(k, g(other)).is_err(), per_width, "{}", k.node);
            }
            let refused = |change: &dyn Fn(&mut Kernel)| {
                let mut other = k.clone();
                change(&mut other);
                let e = contract(&other, g(rows)).err();
                assert!(e.is_some(), "{} accepted a changed node", k.node);
                e.unwrap()
            };
            // Attribute bytes are exact: no extra, missing or altered word.
            refused(&|k| k.params.extend([0; 4]));
            refused(&|k| k.params.push(0));
            // (Bit 0 of the second byte would turn one convolution side into the other.)
            for byte in 0..k.params.len() {
                refused(&|k| k.params[byte] ^= 0x20);
                refused(&|k| k.params.truncate(byte));
            }
            // Every operand is exact in type, rank and extent.
            for input in [true, false] {
                let count = if input {
                    k.inputs.len()
                } else {
                    k.outputs.len()
                };
                for i in 0..count {
                    let slot = move |k: &mut Kernel| {
                        let list = if input { &mut k.inputs } else { &mut k.outputs };
                        list.swap_remove(i)
                    };
                    let put = move |k: &mut Kernel, t: Slot| {
                        let list = if input { &mut k.inputs } else { &mut k.outputs };
                        list.push(t);
                        let last = list.len() - 1;
                        list.swap(i, last);
                    };
                    let axes = if input { &k.inputs[i] } else { &k.outputs[i] }.dims.len();
                    for axis in 0..axes {
                        for step in [1, 64, 128] {
                            refused(&|k| {
                                let mut t = slot(k);
                                t.dims[axis] += step;
                                put(k, t);
                            });
                        }
                    }
                    refused(&|k| {
                        let mut t = slot(k);
                        t.dims.push(1);
                        put(k, t);
                    });
                    refused(&|k| {
                        let mut t = slot(k);
                        t.element = match t.element {
                            Kind::Bf16 => Kind::F32,
                            Kind::F32 => Kind::I32,
                            Kind::I32 => Kind::Bf16,
                        };
                        put(k, t);
                    });
                    refused(&|k| {
                        slot(k);
                    });
                }
            }
            // Other builds of the same sources have no pin here.
            for guid in [
                "gaudium_df_softmax",
                "gaudium_df_softr",
                "gaudium_df_convb",
                "gaudium_ds_gwalk",
                "gaudium_df_",
            ] {
                let e = refused(&|k| k.guid = guid.to_owned());
                assert!(e.contains(guid), "{e}");
            }
        }
        assert_eq!(custom, 46);
    }
    // The checkpoint's own scalars are named when they differ.
    let p = plan(4, 0, false);
    let node = |guid: &str| p.kernels.iter().find(|k| k.guid == guid).unwrap().clone();
    let mut ids = node("gaudium_df_ids");
    ids.params = 248076u32.to_le_bytes().to_vec();
    let e = contract(&ids, g(4)).err().unwrap();
    assert!(e.contains("[248076]") && e.contains("[248077]"), "{e}");
    let mut soft = node("gaudium_ds_softmax");
    soft.params[4..].copy_from_slice(&4096u32.to_le_bytes());
    assert!(contract(&soft, g(4))
        .err()
        .unwrap()
        .contains("[8, 4096, 4096]"));
    let mut next = node("gaudium_df_next");
    next.params = vec![0; 4];
    assert!(contract(&next, g(4)).err().unwrap().contains("[0]"));
    // A convolution without a tap offset would get the glue's 5120-wide default: no launch.
    let mut conv = node("gaudium_df_conv");
    conv.params[4..].fill(0);
    assert!(contract(&conv, g(4)).err().unwrap().contains("[0, 0]"));
}

/// Row permutation of the value caches inside a block of 128 rows.
fn perm(p: u64) -> u64 {
    let j = p & 127;
    (p & !127) + if j < 64 { 2 * j } else { 2 * (j - 64) + 1 }
}

/// Data a descriptor cannot bound, at the owner's fences.
#[derive(Clone, Copy)]
struct Data {
    cursor: u64,
    depth: u64,
    accepted: u64,
    token: u64,
}

/// Tensor accesses of one launch, replayed from the kernel's source with
/// the pinned scalars over every index point: operand slot, coordinate,
/// and the lanes a load uses or a store offers.
fn reach(k: &Kernel, p: &Pinned, d: Data) -> Vec<(usize, [u64; 3], u64)> {
    let s = |i: usize| u64::from(p.scalars[i]);
    let dim = |slot: usize, axis: usize| u64::from(p.dims[slot].get(axis).copied().unwrap_or(1));
    let points = u64::from(p.space.grid[0]);
    let up = |n: u64| n.next_multiple_of(128);
    let mut out = vec![];
    let mut at = |slot: usize, c: [u64; 3], lanes: u64| out.push((slot, c, lanes));
    match k.guid.as_str() {
        "gaudium_df_conv" => {
            for b in 0..points {
                let c0 = 128 * b;
                for (c, row) in [(c0, 0), (c0 + 64, 0), (c0, 1), (c0 + 64, 1)] {
                    at(2, [c, row, 0], 64);
                }
                for t in 0..s(0) {
                    at(0, [c0, t, 0], 128);
                    // Eight group coefficients per block and tap.
                    at(1, [s(1) + 8 * b, t, 0], 8);
                    at(1, [s(1) + s(2) + 8 * b, t, 0], 8);
                    at(3, [c0, t, 0], 128);
                }
            }
        }
        "gaudium_df_attn_prep" => {
            at(7, [0; 3], 1);
            for i in 0..points {
                let (query, h) = if i < 16 { (true, i) } else { (false, i - 16) };
                let weight = if query { 3 } else { 4 };
                at(weight, [0; 3], 64);
                at(weight, [64, 0, 0], 64);
                for t in 0..s(0) {
                    at(if query { 0 } else { 1 }, [128 * h, t, 0], 128);
                    for table in [5, 6] {
                        at(table, [0, d.cursor + t, 0], 64);
                        at(table, [64, d.cursor + t, 0], 64);
                    }
                    if query {
                        at(8, [0, (h % 8) * s(0) + t, h / 8], 128);
                    } else {
                        at(9, [0, t, h], 128);
                        at(2, [128 * h, t, 0], 128);
                        at(10, [0, 2 * t, h], 128);
                    }
                }
            }
        }
        "gaudium_df_ctx" | "gaudium_ds_ctxr" => {
            let ring = (k.guid == "gaudium_ds_ctxr").then(|| s(1));
            at(5, [0; 3], 1);
            if ring.is_none() {
                at(7, [0; 3], 1);
                at(7, [1, 0, 0], 1);
            }
            for h in 0..points {
                at(2, [0; 3], 64);
                at(2, [64, 0, 0], 64);
                for t in 0..s(0) {
                    at(6, [t, 0, 0], 1);
                    let slot = ring.map_or(d.cursor + t, |r| (d.cursor + t) % r);
                    at(0, [128 * h, t, 0], 128);
                    for table in [3, 4] {
                        at(table, [0, d.cursor + d.depth, 0], 64);
                        at(table, [64, d.cursor + d.depth, 0], 64);
                    }
                    at(8, [0, slot, h], 128);
                    at(1, [128 * h, t, 0], 128);
                    at(9, [0, perm(slot), h], 128);
                }
            }
        }
        "gaudium_ds_softmax" | "gaudium_ds_softr" => {
            let (block, rows, window) = (s(0), s(1), s(2));
            let r = dim(0, 1);
            at(2, [0; 3], 1);
            at(3, [0; 3], 1);
            // Loaded context ranges, in steps of 64. The stores cover the row.
            let swept: Vec<(u64, u64)> = if k.guid == "gaudium_ds_softmax" {
                at(3, [1, 0, 0], 1);
                let end = up(d.cursor).min(rows);
                vec![(d.cursor.saturating_sub(window - 1) & !127, end)]
            } else {
                let hi = (d.cursor + rows - 1) % rows + 1;
                let most = (window - 1).min(d.cursor);
                let a0 = hi.saturating_sub(most) & !127;
                let a1 = if most == 0 { a0 } else { up(hi) };
                let b0 = ((rows - most.saturating_sub(hi)) & !127).max(a1);
                vec![(a0, a1), (b0, rows)]
            };
            for point in 0..points {
                let (row, g) = (point % r, point / r);
                // Block row t reads block keys 0..=t.
                at(1, [0, row, g], row % block + 1);
                for &(from, to) in &swept {
                    assert!(from <= to && to <= rows && from % 128 == 0 && to % 128 == 0);
                    for j in (from..to).step_by(64) {
                        at(0, [j, row, g], 64);
                    }
                }
                at(5, [0, row, g], 128);
                for j in (0..rows).step_by(128) {
                    at(4, [j, row, g], 128);
                }
            }
        }
        "gaudium_df_post" => {
            for h in 0..points {
                for t in 0..s(0) {
                    at(0, [0, (h % 8) * s(0) + t, h / 8], 128);
                    at(1, [128 * h, t, 0], 128);
                }
            }
        }
        "gaudium_df_topk1" => {
            let (chunks, vectors) = (s(0), s(1));
            let each = vectors.div_ceil(chunks);
            // Chunk-local indices fit the 16-bit half of a sort key.
            assert!(128 * each <= 1 << 16);
            for point in 0..points {
                let (c, t) = (point % chunks, point / chunks);
                let (v0, v1) = (c * each, ((c + 1) * each).min(vectors));
                // A chunk holds 16 candidates and fits the 256 local vectors.
                assert!(v0 < v1 && 2 * (v1 - v0) <= 256);
                for v in v0..v1 {
                    at(0, [128 * v, t, 0], 128);
                }
                at(1, [0, c, t], 64);
                at(2, [0, c, t], 64);
            }
        }
        "gaudium_df_topk2" => {
            assert!(s(0) <= 32);
            for t in 0..points {
                for c in 0..s(0) {
                    at(0, [0, c, t], 16);
                    at(1, [0, c, t], 16);
                }
                for rank in 0..16 {
                    at(2, [rank, t, 0], 64);
                    at(3, [rank, t, 0], 64);
                }
            }
        }
        "gaudium_df_score" => {
            at(5, [0; 3], 1);
            for step in 0..points {
                let row = step + 1;
                at(2, [0, row, 0], 128);
                at(2, [128, row, 0], 128);
                at(1, [0, row, 0], 16);
                for prior in 0..16 {
                    if step > 0 {
                        at(0, [prior, step, 0], 1);
                    }
                    for table in [3, 4] {
                        at(table, [0, d.token, 0], 128);
                        at(table, [128, d.token, 0], 128);
                    }
                    at(0, [prior, row, 0], 1);
                    at(6, [0, prior, step], 64);
                }
            }
        }
        "gaudium_df_walk" => {
            for step in 0..dim(0, 2) {
                for prior in 0..16 {
                    at(0, [0, prior, step], 16);
                }
                at(1, [0, step + 1, 0], 16);
                for list in [2, 3, 4] {
                    at(list, [step, 0, 0], 64);
                }
            }
        }
        "gaudium_df_ids" => {
            at(1, [0; 3], 1);
            at(0, [0, d.accepted, 0], 1);
            for j in 0..dim(2, 0) {
                at(2, [j, 0, 0], 1);
            }
        }
        "gaudium_df_next" => {
            let (n, chain) = (dim(5, 0), s(0));
            // The chain fills the step: no runner-up is read.
            assert_eq!(n, chain + 1);
            at(1, [0; 3], 1);
            at(0, [0, d.accepted, 0], 1);
            at(5, [0; 3], 1);
            for j in 0..chain {
                at(2, [j, 0, 0], 1);
                at(5, [1 + j, 0, 0], 1);
            }
        }
        other => panic!("no source replay for {other}"),
    }
    out
}

#[test]
fn every_access_of_the_kernel_sources_stays_inside_the_pinned_views() {
    // Outputs a launch stores whole, by operand slot.
    let whole: BTreeMap<&str, &[usize]> = BTreeMap::from([
        ("gaudium_df_conv", &[3][..]),
        ("gaudium_df_attn_prep", &[8]),
        ("gaudium_df_ctx", &[]),
        ("gaudium_ds_ctxr", &[]),
        ("gaudium_ds_softmax", &[4, 5]),
        ("gaudium_ds_softr", &[4, 5]),
        ("gaudium_df_post", &[1]),
        ("gaudium_df_topk1", &[1, 2]),
        ("gaudium_df_topk2", &[2, 3]),
        ("gaudium_df_score", &[6]),
        ("gaudium_df_walk", &[2, 3, 4]),
        ("gaudium_df_ids", &[2]),
        ("gaudium_df_next", &[5]),
    ]);
    for (rows, nvd, ring) in STEPS {
        let p = plan(rows, nvd, ring);
        let mut seen = vec![];
        for k in p.kernels.iter().filter(|k| is_custom(&k.guid)) {
            let pin = pinned(k, rows);
            if seen.contains(&(pin.file, pin.scalars)) {
                continue;
            }
            seen.push((pin.file, pin.scalars));
            // The context pass stores every verified row of a linear cache.
            let last = match k.guid.as_str() {
                "gaudium_df_ctx" => POSITIONS - rows,
                _ => POSITIONS,
            };
            let cursors = [
                0, 1, 7, 127, 128, 2047, 2048, 2049, 2431, 2432, 2433, 4000, last,
            ];
            for cursor in cursors.into_iter().filter(|&c| c <= last) {
                let d = Data {
                    cursor,
                    depth: 255,
                    accepted: rows - 1,
                    token: 248319,
                };
                let inputs = k.inputs.len();
                let size = |slot: usize, axis: usize| {
                    u64::from(pin.dims[slot].get(axis).copied().unwrap_or(1))
                };
                let mut stored: Vec<Vec<bool>> = (0..pin.dims.len())
                    .map(|slot| {
                        vec![false; (size(slot, 0) * size(slot, 1) * size(slot, 2)) as usize]
                    })
                    .collect();
                for (slot, c, lanes) in reach(k, &pin, d) {
                    let what = format!("{} slot {slot} at {c:?}, cursor {cursor}", k.node);
                    assert!(c[1] < size(slot, 1) && c[2] < size(slot, 2), "{what}");
                    if slot < inputs {
                        // Every lane a load uses is inside the tensor.
                        assert!(c[0] + lanes <= size(slot, 0), "{what}");
                        continue;
                    }
                    // A store starts inside its row. Lanes past the row are culled.
                    assert!(c[0] < size(slot, 0), "{what}");
                    let row = (c[2] * size(slot, 1) + c[1]) * size(slot, 0);
                    for x in c[0]..(c[0] + lanes).min(size(slot, 0)) {
                        stored[slot][(row + x) as usize] = true;
                    }
                }
                for slot in inputs..pin.dims.len() {
                    let count = stored[slot].iter().filter(|&&b| b).count() as u64;
                    if whole[k.guid.as_str()].contains(&slot) {
                        assert_eq!(count, stored[slot].len() as u64, "{} slot {slot}", k.node);
                    } else if k.guid.contains("ctx") {
                        // One key or value row per verified row and head.
                        assert_eq!(count, 128 * rows * 2, "{}", k.node);
                    } else {
                        // Block keys and values: the block's 8 rows of each head.
                        assert_eq!(count, 128 * 8 * 2, "{}", k.node);
                    }
                }
            }
        }
        assert_eq!(seen.len(), 12);
    }
}

/// One section of a little-endian ELF32 object.
fn section<'a>(object: &'a [u8], name: &str) -> &'a [u8] {
    let word = |at: usize| u32::from_le_bytes(object[at..at + 4].try_into().unwrap()) as usize;
    let half = |at: usize| u16::from_le_bytes(object[at..at + 2].try_into().unwrap()) as usize;
    let (table, entry, count, strings) = (word(32), half(46), half(48), half(50));
    let body = |i: usize| {
        let at = table + i * entry;
        &object[word(at + 16)..word(at + 16) + word(at + 20)]
    };
    let names = body(strings);
    let found: Vec<usize> = (1..count)
        .filter(|&i| {
            names[word(table + i * entry)..].starts_with(&[name.as_bytes(), &[0]].concat())
        })
        .collect();
    assert_eq!(found.len(), 1, "{name}");
    body(found[0])
}

#[test]
#[ignore = "host only, requires GAUDIUM_KERNELS with the release objects"]
fn release_objects_match_the_pins_the_sources_and_the_launches() {
    let dir = PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
    let sources = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../kernels/tpc");
    let source = BTreeMap::from([
        (CONV.0, "df_conv"),
        (ATTN_PREP.0, "df_attn_prep"),
        (CTX.0, "df_ctx"),
        (CTX_RING.0, "ds_ctxr"),
        (SOFTMAX.0, "df_softmax"),
        (SOFTMAX_RING.0, "ds_softr"),
        (POST.0, "df_post"),
        (TOPK1.0, "df_topk"),
        (TOPK2.0, "df_topk"),
        (SCORE.0, "df_select"),
        (WALK.0, "df_select"),
        (IDS.0, "df_ids"),
        (NEXT.0, "df_next"),
    ]);
    let mut files = vec![];
    let mut encoded = 0;
    for (rows, nvd, ring) in STEPS {
        let p = plan(rows, nvd, ring);
        let (owned, all) = launches(&p, Layout::Whole);
        let code = owned[2];
        for l in all {
            let Program {
                file,
                spec,
                scalars,
                space,
            } = l.program;
            let data = experts::object(&dir, file).unwrap();
            let kernel = experts::checked(&data, file, spec).unwrap();
            let lookup = LOOKUP.contains(&file);
            assert_eq!(
                (kernel.needs_h6(), kernel.small_vlm()),
                (lookup, lookup),
                "{file}"
            );
            // The compiler's own record of the object (`TPCProgramHeader`).
            let meta = section(&data, ".tpc_metadata");
            assert_eq!(meta[4] != 0, lookup, "{file} special functions");
            assert_eq!(usize::from(meta[12]), spec.scalar_words, "{file} scalars");
            assert_eq!(meta[28..30], [0; 2], "{file} read-modify-write stores");
            assert_eq!(meta[41], 1, "{file} 32-bit index registers");
            let text = std::fs::read(sources.join(format!("{}_gaudi2.c", source[file]))).unwrap();
            assert_eq!(section(&data, ".source"), text, "{file} source");
            // A lookup kernel only launches through the owner of the tables.
            let launch = kernel.launch(&owned, code, &l.args, scalars, space, Cache::Prefetch);
            assert_eq!(launch.is_ok(), !lookup, "{}", l.kernel.node);
            encoded += usize::from(!lookup);
            if !files.contains(&file) {
                files.push(file);
            }
        }
    }
    files.sort_unstable();
    let mut want: Vec<&str> = source.keys().copied().collect();
    want.sort_unstable();
    assert_eq!(files, want);
    assert_eq!(encoded, 6 * (46 - 15));
}

#[test]
fn b2_custom_launches_bind_refuse_single_conv_and_replay_convb_boundary() {
    use crate::engine::qwen4::direct::draft::batch::{BatchGeometry, BatchedDraftPlan};
    for (nvd, ring) in [(DV, true), (0, false)] {
        let mut dc = drafter_cfg();
        dc.nvd = nvd;
        dc.plan_context(POSITIONS, 64, ring);
        let p = BatchedDraftPlan::build(&spec_35b(), &dc, BatchGeometry::b2_k3()).unwrap();
        let mut hbm = Arena::hbm(HBM, 8 << 30).unwrap();
        let weights = hbm.persistent(p.weights.bytes(), CACHE_LINE).unwrap();
        let lane0 = hbm.persistent(p.lane.bytes(), CACHE_LINE).unwrap();
        let lane1 = hbm.persistent(p.lane.bytes(), CACHE_LINE).unwrap();
        let ext: BTreeMap<String, Span> = p
            .inputs
            .iter()
            .chain(&p.shared)
            .map(|(n, &b)| (n.clone(), hbm.persistent(b, CACHE_LINE).unwrap()))
            .collect();
        let scratch = hbm
            .persistent(p.scratch_bytes(Layout::Whole), CACHE_LINE)
            .unwrap();
        let b = p
            .bind(weights, &[lane0, lane1], scratch, Layout::Whole, &ext)
            .unwrap();

        let mut counts = BTreeMap::<&str, usize>::new();
        for k in &p.kernels {
            let prog = contract_batched(k, p.geometry).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(prog.is_some(), is_custom(&k.guid), "{}", k.node);
            let Some(prog) = prog else { continue };
            *counts.entry(k.guid.as_str()).or_default() += 1;
            let args: Vec<Tensor> = k
                .inputs
                .iter()
                .chain(&k.outputs)
                .map(|t| {
                    let dims: Vec<u32> = t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
                    Tensor::dense(b.tensor(&t.name).unwrap(), &dims).unwrap()
                })
                .collect();
            (prog.spec.validate)(&args, prog.scalars, &prog.space)
                .unwrap_or_else(|e| panic!("{}: {e}", k.node));

            // Single-lane contract MUST refuse batched `gaudium_df_convb` and 16-row topk.
            if matches!(
                k.guid.as_str(),
                "gaudium_df_convb" | "gaudium_df_topk1" | "gaudium_df_topk2"
            ) {
                assert!(
                    contract(k, Geometry { rows: 4, lmax: POSITIONS }).is_err(),
                    "single-lane contract accepted batched {}",
                    k.node
                );
            }
        }
        let (ctx, soft) = if ring {
            ("gaudium_ds_ctxr", "gaudium_ds_softr")
        } else {
            ("gaudium_df_ctx", "gaudium_ds_softmax")
        };
        let want = BTreeMap::from([
            (ctx, 10),
            (soft, 10),
            ("gaudium_df_attn_prep", 10),
            ("gaudium_df_convb", 20),
            ("gaudium_df_ids", 2),
            ("gaudium_df_next", 2),
            ("gaudium_df_post", 10),
            ("gaudium_df_score", 2),
            ("gaudium_df_topk1", 1),
            ("gaudium_df_topk2", 1),
            ("gaudium_df_walk", 2),
        ]);
        assert_eq!(counts, want);

        // Batched contract MUST refuse single-block `gaudium_df_conv`.
        let mut bad_conv = p
            .kernels
            .iter()
            .find(|k| k.guid == "gaudium_df_convb")
            .unwrap()
            .clone();
        bad_conv.guid = "gaudium_df_conv".to_owned();
        bad_conv.params.truncate(8);
        assert!(contract_batched(&bad_conv, p.geometry).is_err());

        // Replay `df_conv_gaudi2.c -DBLOCKS` boundary reset: row 8 (start of lane 1) must
        // NEVER depend on row 7 (end of lane 0), and all loads/stores stay in-bounds.
        let convb = p
            .kernels
            .iter()
            .find(|k| k.guid == "gaudium_df_convb")
            .unwrap();
        let read = glue_batched(convb).unwrap();
        let (pin, _) = select_batched(convb, &read).unwrap();
        assert_eq!(pin.scalars, &[16, 0, 128, 8]);
        let (t_total, blk) = (pin.scalars[0], pin.scalars[3]);
        let mut left = 0u32;
        let mut reset_rows = vec![];
        for t in 0..t_total {
            let first = left == 0;
            if first {
                left = blk;
                reset_rows.push(t);
            }
            left -= 1;
        }
        assert_eq!(reset_rows, vec![0, 8], "convb must reset history at both lane 0 and lane 1 starts");
    }
}

#[test]
#[ignore = "host only, requires GAUDIUM_KERNELS with df_convb_gaudi2.o and B=2 objects"]
fn b2_release_objects_match_pins_sources_and_launches() {
    use crate::engine::qwen4::direct::draft::batch::{BatchGeometry, BatchedDraftPlan};
    let dir = PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
    let sources = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../kernels/tpc");
    let mut dc = drafter_cfg();
    dc.nvd = DV;
    dc.plan_context(POSITIONS, 64, true);
    let p = BatchedDraftPlan::build(&spec_35b(), &dc, BatchGeometry::b2_k3()).unwrap();
    let mut hbm = Arena::hbm(HBM, 8 << 30).unwrap();
    let weights = hbm.persistent(p.weights.bytes(), CACHE_LINE).unwrap();
    let lane0 = hbm.persistent(p.lane.bytes(), CACHE_LINE).unwrap();
    let lane1 = hbm.persistent(p.lane.bytes(), CACHE_LINE).unwrap();
    let ext: BTreeMap<String, Span> = p
        .inputs
        .iter()
        .chain(&p.shared)
        .map(|(n, &b)| (n.clone(), hbm.persistent(b, CACHE_LINE).unwrap()))
        .collect();
    let scratch = hbm
        .persistent(p.scratch_bytes(Layout::Whole), CACHE_LINE)
        .unwrap();
    let code = hbm.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
    let b = p
        .bind(weights, &[lane0, lane1], scratch, Layout::Whole, &ext)
        .unwrap();
    let mut owned = vec![weights, lane0, lane1, scratch, code];
    owned.extend(ext.values().copied());

    let mut convb_checked = 0;
    for k in &p.kernels {
        let Some(prog) = contract_batched(k, p.geometry).unwrap() else {
            continue;
        };
        let data = experts::object(&dir, prog.file).unwrap();
        let kernel = experts::checked(&data, prog.file, prog.spec).unwrap();
        let lookup = LOOKUP.contains(&prog.file);
        assert_eq!((kernel.needs_h6(), kernel.small_vlm()), (lookup, lookup), "{}", prog.file);
        let meta = section(&data, ".tpc_metadata");
        assert_eq!(meta[4] != 0, lookup, "{} special_fn", prog.file);
        assert_eq!(usize::from(meta[12]), prog.spec.scalar_words, "{} scalars", prog.file);
        assert_eq!(meta[28..30], [0; 2], "{} rmw", prog.file);
        assert_eq!(meta[41], 1, "{} idx32", prog.file);
        if prog.file == CONVB.0 {
            let text = std::fs::read(sources.join("df_conv_gaudi2.c")).unwrap();
            assert_eq!(section(&data, ".source"), text, "df_convb source");
            convb_checked += 1;
        }
        let args: Vec<Tensor> = k
            .inputs
            .iter()
            .chain(&k.outputs)
            .map(|t| {
                let dims: Vec<u32> = t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
                Tensor::dense(b.tensor(&t.name).unwrap(), &dims).unwrap()
            })
            .collect();
        let launch = kernel.launch(&owned, code, &args, prog.scalars, prog.space, Cache::Prefetch);
        assert_eq!(launch.is_ok(), !lookup, "{}", k.node);
    }
    assert_eq!(convb_checked, 20);
}

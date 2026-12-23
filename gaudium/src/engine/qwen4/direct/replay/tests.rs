use super::*;
use crate::{
    engine::qwen4::{
        direct::{
            experts,
            planner::{RowsBindings, RowsPlan, RING, WIDTHS},
        },
        tests::spec_35b,
    },
    synapse::{
        ffi::SynDataType,
        graph::{NodeIoView, TensorId},
        ops::u32_params,
    },
};
use g2cf_exec::{
    arena::{Arena, Span, SRAM_BYTES},
    kernel::Kernel,
    packets::PacketError,
    tpc::{Cache, Tensor, KERNEL_BYTES},
};
use std::{
    collections::{BTreeMap, HashMap},
    path::PathBuf,
};

const MODEL: u64 = 0x1001_6000_0000_0000;
const SLAB: u64 = 96 << 30;

fn plans() -> Vec<RowsPlan> {
    WIDTHS
        .iter()
        .map(|&rows| RowsPlan::build(&spec_35b(), rows).unwrap())
        .collect()
}

// One model for all widths. The slab is private to a step, so every width
// may start it at the same address.
fn bind(plan: &RowsPlan) -> RowsBindings<'_> {
    let hbm = Arena::hbm(MODEL, 128 << 30).unwrap().backing();
    let model = hbm.subspan(0, plan.layout.bytes()).unwrap();
    let scratch = hbm.subspan(SLAB, plan.scratch_bytes).unwrap();
    assert!(plan.layout.bytes() <= SLAB);
    plan.bind(model, scratch).unwrap()
}

fn sequence(guid: &str) -> bool {
    [
        "gaudium_gdn_",
        "gaudium_qsa_",
        "gaudium_attn_",
        "gaudium_ple_",
        "gaudium_accept_",
    ]
    .iter()
    .any(|p| guid.starts_with(p))
}

fn span(b: &RowsBindings<'_>, node: &NodeIoView<'_>, output: bool, i: usize, parity: bool) -> Span {
    let t = if output {
        &node.outputs[i]
    } else {
        &node.inputs[i]
    };
    b.tensor(t.name, parity).unwrap()
}

// Use the real graph and layout at both state parities. Keep one set of
// arguments per GUID for the negative cases and release authentication.
fn cases(plan: &RowsPlan) -> BTreeMap<String, (Program, Vec<Tensor>)> {
    let bindings = bind(plan);
    let graph = &plan.graph;
    let mut cases = BTreeMap::new();
    let mut count = 0;
    for node in graph.node_io_views() {
        let Some(p) = contract_ctx(node.guid, plan.rows, plan.max_ctx, false) else {
            assert!(!sequence(node.guid), "missing {}", node.guid);
            continue;
        };
        assert!(sequence(node.guid));
        count += 1;
        let fields = node.inputs.iter().chain(&node.outputs);
        let operands: Vec<_> = fields
            .clone()
            .enumerate()
            .map(|(i, t)| {
                let element = match graph.tensor_dtype(TensorId(t.id)) {
                    SynDataType::Bf16 => Bf16,
                    SynDataType::Float => F32,
                    SynDataType::Int32 => I32,
                    _ => panic!("unexpected dtype for {}", t.name),
                };
                if i < node.inputs.len() {
                    Input(element)
                } else {
                    Output(element)
                }
            })
            .collect();
        assert_eq!(p.spec.operands, operands, "{}", node.name);
        assert_eq!(p.spec.scalar_words, p.scalars.len());
        assert!(operands.len() <= 16, "{}", node.name);
        // The glue augments graph parameters with sizes and derived constants.
        let params = match node.guid {
            "gaudium_gdn_prep" | "gaudium_gdn_f32r" | "gaudium_gdn_post" | "gaudium_ple_conv" => {
                &p.scalars[1..]
            }
            "gaudium_gdn_gate"
            | "gaudium_ple_gate"
            | "gaudium_attn_post_f32"
            | "gaudium_accept_t" => &[],
            "gaudium_attn_prep" => &p.scalars[1..2],
            "gaudium_qsa_gather" => &p.scalars[1..3],
            _ => p.scalars,
        };
        assert_eq!(
            graph.node_params(node.name).unwrap_or_default(),
            u32_params(params),
            "{}",
            node.name
        );
        let [args, _] = [false, true].map(|parity| {
            let args = fields
                .clone()
                .map(|t| {
                    let span = bindings.tensor(t.name, parity).unwrap();
                    assert_eq!(span.bytes(), t.bytes, "{}", t.name);
                    let dims: Vec<_> = t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
                    Tensor::dense(span, &dims).unwrap()
                })
                .collect::<Vec<_>>();
            (p.spec.validate)(&args, p.scalars, &p.space)
                .unwrap_or_else(|e| panic!("{}: {e}", node.name));
            // The SDK refuses a launch whose output shares bytes with another operand.
            for (i, out) in args.iter().enumerate().skip(node.inputs.len()) {
                for (j, other) in args.iter().enumerate() {
                    assert!(
                        i == j || !out.buffer.overlaps(other.buffer),
                        "{} operands {i} and {j}",
                        node.name
                    );
                }
            }
            args
        });
        cases.entry(node.guid.to_owned()).or_insert((p, args));
    }
    // 30 recurrent layers, one embedding layer, 10 attention layers, one accept.
    assert_eq!((count, cases.len()), (30 * 4 + 2 + 10 * 8 + 1, 15));
    cases
}

// A pinned program refuses a foreign object, a missing operand, any changed
// scalar word and any view that is not exactly its dense, aligned extent.
fn refuses(p: &Program, args: &[Tensor]) {
    let check = p.spec.validate;
    assert!(p
        .spec
        .authenticate(Kernel::binary(&[0; 32]).unwrap())
        .is_err());
    assert!(check(&args[1..], p.scalars, &p.space).is_err());
    if !p.scalars.is_empty() {
        assert!(check(args, &[], &p.space).is_err());
    }
    for i in 0..p.scalars.len() {
        let mut changed = p.scalars.to_vec();
        changed[i] ^= 1;
        assert!(check(args, &changed, &p.space).is_err());
    }
    for i in 0..args.len() {
        let mut wrong = args.to_vec();
        for axis in 0..5 {
            wrong[i].size[axis] += 1;
            assert!(check(&wrong, p.scalars, &p.space).is_err());
            wrong[i] = args[i];
        }
        wrong[i].stride[0] += 1;
        assert!(check(&wrong, p.scalars, &p.space).is_err());
        wrong[i] = args[i];
        let b = args[i].buffer;
        let extended = Arena::hbm(MODEL, b.bytes() + 1).unwrap().backing();
        for buffer in [
            b.subspan(0, b.bytes() - 1).unwrap(),
            extended,
            extended.subspan(1, b.bytes()).unwrap(),
        ] {
            wrong[i].buffer = buffer;
            assert!(check(&wrong, p.scalars, &p.space).is_err());
        }
    }
    let mut altered = [p.space; 6];
    altered[0].base[0] += 1;
    altered[1].grid[0] += 1;
    altered[2].box_size[0] += 1;
    altered[3].first_tpc += 1;
    altered[4].grid[1] += 1;
    altered[5].box_size[1] += 1;
    for wrong in altered {
        assert!(check(args, p.scalars, &wrong).is_err());
    }
}

// The points of every dispatched box, as the SDK trims the last box of an axis.
fn points(space: &IndexSpace) -> Vec<[u32; 2]> {
    let [x, y, 1, 1, 1] = space.grid else {
        panic!("unexpected grid")
    };
    let [w, h, 1, 1, 1] = space.box_size else {
        panic!("unexpected box")
    };
    assert!(w >= 1 && w <= x && h >= 1 && h <= y);
    assert!(x.div_ceil(w) * y.div_ceil(h) <= 24);
    assert_eq!((space.base, space.first_tpc), ([0; 5], 0));
    let mut all = vec![];
    for bx in (0..x).step_by(w as usize) {
        for by in (0..y).step_by(h as usize) {
            for i in bx..(bx + w).min(x) {
                all.extend((by..(by + h).min(y)).map(|j| [i, j]));
            }
        }
    }
    all
}

#[test]
fn the_score_grid_covers_each_chunk_and_row_once() {
    // T16 is a kernel contract for grouped rows, independent of the
    // single-lane DFlash2 schedule. Exercise its full grid here too.
    for rows in WIDTHS.map(|r| r as u32).into_iter().chain([16]) {
        let pinned = contract("gaudium_qsa_score", rows.into()).unwrap();
        assert_eq!(score_space(1, rows), pinned.space);
        for chunks in 1..=MAX_CHUNKS {
            let p = contract_ctx("gaudium_qsa_score", rows.into(), u64::from(chunks) * 4096, false);
            let space = p.unwrap().space;
            assert_eq!(space, score_space(chunks, rows));
            let mut seen = points(&space);
            seen.sort_unstable();
            let want: Vec<_> = (0..chunks)
                .flat_map(|c| (0..rows).map(move |r| [c, r]))
                .collect();
            assert_eq!(seen, want, "T{rows} chunks {chunks}");
        }
    }
    assert!(RowsPlan::build_ctx(&spec_35b(), 16, 8192).is_err());
    for guid in ["gaudium_qsa_score", "gaudium_attn_prep", "gaudium_gdn_f32r"] {
        for ctx in [0, 1, 4095, 4097, 6144, 257 * 4096, u64::MAX] {
            assert!(contract_ctx(guid, 8, ctx, false).is_none());
        }
        assert!(contract_ctx(guid, 3, 8192, false).is_none());
        assert!(contract_ctx(guid, 15, 8192, false).is_none());
        assert!(contract_ctx(guid, 16, 8192, false).is_some());
        assert!(contract_ctx(guid, 17, 8192, false).is_none());
    }
}

// The real graph of a long context binds the pinned objects of one chunk.
// Only the cache-shaped views and the score grid follow the context.
#[test]
fn long_contexts_keep_the_pinned_objects_and_bind_every_chunk() {
    let spec = spec_35b();
    for (chunks, widths) in [
        (2, &[1, 8, 64][..]),
        // An odd chunk count: a short last score box and a partial mask word.
        (33, &WIDTHS[..]),
        (256, &[1, 8, 64][..]),
    ] {
        let ctx = chunks * 4096;
        for &rows in widths {
            let plan = RowsPlan::build_ctx(&spec, rows, ctx).unwrap();
            let (c, r) = (chunks as u32, rows as u32);
            let found = cases(&plan);
            for (guid, (p, args)) in &found {
                let one = contract(guid, rows).unwrap();
                assert_eq!(
                    (p.file, p.spec.text_sha384, p.scalars, p.spec.operands),
                    (one.file, one.spec.text_sha384, one.scalars, one.spec.operands),
                    "{guid}"
                );
                assert!(spans(guid, args, ctx));
                let chunked = Chunked::of(guid).is_some();
                assert_eq!(chunked, !spans(guid, args, ctx + 4096), "{guid}");
                assert_eq!(chunked, !spans(guid, args, 4096), "{guid}");
                // The one-chunk contract refuses the views of a longer context.
                assert_eq!(
                    (one.spec.validate)(args, one.scalars, &one.space).is_err(),
                    chunked,
                    "{guid}"
                );
                if guid == "gaudium_qsa_score" {
                    assert_eq!(p.space, score_space(c, r));
                    assert_eq!(points(&p.space).len() as u32, c * r);
                } else {
                    assert_eq!(p.space, one.space, "{guid}");
                }
                refuses(p, args);
            }
            let size = |guid: &str, i: usize| found[guid].1[i].size;
            // A compact query block, whole caches, and a mask bit per block.
            assert_eq!(found["gaudium_attn_prep"].0.scalars, [r, 0, 1, 4096]);
            assert_eq!(size("gaudium_attn_prep", 8), [256, 8 * r, 2, 1, 1]);
            assert_eq!(size("gaudium_attn_prep", 9), [256, 4096, 2 * c, 1, 1]);
            assert_eq!(size("gaudium_attn_prep", 5), [128, 4096 * c, 1, 1, 1]);
            assert_eq!(size("gaudium_qsa_prep", 8), [128, 1024 * c, 1, 1, 1]);
            assert_eq!(size("gaudium_qsa_score", 0), [1024 * c, 4 * r, 1, 1, 1]);
            // The two-output selection object ranks every block of the context.
            let (select, args) = &found["gaudium_qsa_select"];
            assert_eq!(select.file, "qsa_selectb_gaudi2.o");
            assert_eq!(args.len(), 5);
            assert!(u64::from(1024 * c) <= crate::engine::qwen4::graphs::QSA_SELECT_MAX_BLOCKS);
            assert_eq!(args[3].size, [64, 2 * c, r, 1, 1]);
            assert_eq!(args[4].size, [64, c.div_ceil(2), r, 1, 1]);
            assert_eq!(size("gaudium_qsa_gather", 3), args[4].size);
            assert_eq!(size("gaudium_qsa_gather", 6), [256, 2176, 2 * r, 1, 1]);
            // A validator refuses consistent views of another context on its grid.
            if chunks == 33 {
                let other = RowsPlan::build_ctx(&spec, rows, 2 * 4096).unwrap();
                let (short, args) = &cases(&other)["gaudium_qsa_score"];
                let (long, _) = &found["gaudium_qsa_score"];
                assert!((long.spec.validate)(args, long.scalars, &long.space).is_err());
                assert!((long.spec.validate)(args, short.scalars, &short.space).is_ok());
            }
        }
    }
}

#[test]
fn replay_contracts_match_the_graph_at_every_width_and_parity() {
    assert!(contract("gaudium_gdn_f32r", 3).is_none());
    assert!(contract("gaudium_gdn_f32r", 15).is_none());
    assert!(contract("gaudium_gdn_f32r", 17).is_none());
    assert!(contract("gaudium_gdn_f32v", 2).is_none());
    for plan in plans() {
        let rows = plan.rows as u32;
        let cases = cases(&plan);
        let ns = match rows {
            1 | 2 => 24,
            4 => 12,
            8 => 6,
            32 | 64 => 1,
            _ => unreachable!(),
        };
        assert_eq!(
            cases["gaudium_qsa_gather"].0.scalars,
            [rows, 0, 512, ns, 12]
        );
        assert_eq!(cases["gaudium_attn_prep"].0.scalars, [rows, 0, 1, 4096]);
        assert_eq!(cases["gaudium_gdn_prep"].0.scalars, [rows, 18]);
        assert_eq!(cases["gaudium_gdn_f32r"].0.scalars, [rows, 0]);
        assert_eq!(cases["gaudium_ple_conv"].0.scalars, [rows, 1]);
        assert!(cases["gaudium_accept_t"].0.scalars.is_empty());
        for (guid, (p, args)) in cases {
            let check = p.spec.validate;
            refuses(&p, &args);
            // Independently check the index geometry returned by the glue.
            let (grid, boxes) = match guid.as_str() {
                "gaudium_gdn_prep" | "gaudium_ple_conv" => ([64, 1], 16),
                "gaudium_gdn_f32r" | "gaudium_gdn_post" => ([32, 1], 16),
                "gaudium_ple_gate" => ([4, rows], (4 * rows).min(16)),
                "gaudium_attn_prep" => ([18, 1], 18),
                "gaudium_qsa_prep" | "gaudium_qsa_select" => ([rows, 1], rows.min(16)),
                "gaudium_qsa_score" => ([1, rows], rows.min(16)),
                "gaudium_qsa_gather" => (
                    [rows, (48 / rows).clamp(1, 24)],
                    if rows >= 32 { 16 } else { 24 },
                ),
                "gaudium_qsa_sp_softmax" => ([16 * rows, 1], 16),
                "gaudium_qsa_sp_out" => ([8 * rows, 2], 16),
                "gaudium_attn_post_f32" => ([16, 1], 16),
                _ => ([1, 1], 1),
            };
            assert_eq!(p.space.grid, [grid[0], grid[1], 1, 1, 1], "{guid}");
            assert_eq!(p.space.base, [0; 5]);
            assert_eq!(p.space.first_tpc, 0);
            let mut count = 1;
            for (dim, width) in p.space.grid.into_iter().zip(p.space.box_size) {
                assert_eq!(dim % width, 0);
                count *= dim / width;
            }
            assert_eq!(count, boxes, "{guid}");
            let mut altered = [p.space; 4];
            altered[0].base[0] += 1;
            altered[1].grid[0] += 1;
            altered[2].box_size[0] += 1;
            altered[3].first_tpc += 1;
            for wrong in altered {
                assert!(check(&args, p.scalars, &wrong).is_err());
            }
        }
    }
}

// What a step reads at one parity is what the previous step wrote at the
// other, row for row, at every pair of widths.
#[test]
fn every_width_reads_the_state_the_previous_step_wrote() {
    let plans = plans();
    for reader in &plans {
        let rb = bind(reader);
        for writer in &plans {
            let wb = bind(writer);
            let rows = writer.rows;
            let written: BTreeMap<_, _> = writer
                .graph
                .node_io_views()
                .into_iter()
                .map(|n| (n.name, n))
                .collect();
            let mut pairs = 0;
            for r in &reader.graph.node_io_views() {
                if !sequence(r.guid) {
                    continue;
                }
                let w = &written[r.name];
                assert_eq!(r.guid, w.guid);
                // (input slot of the reader, node and output slot of the writer)
                let links: &[(usize, usize)] = match r.guid {
                    "gaudium_gdn_prep" => &[(2, 4)],
                    "gaudium_gdn_f32r" => &[(0, 1), (7, 2)],
                    "gaudium_ple_conv" => &[(3, 1)],
                    _ => &[],
                };
                for parity in [false, true] {
                    for &(i, o) in links {
                        let read = span(&rb, r, false, i, parity);
                        let wrote = span(&wb, w, true, o, !parity);
                        assert_eq!(read.address(), wrote.address(), "{}", r.name);
                        let whole = r.guid == "gaudium_gdn_f32r" && i == 0;
                        let part = if whole {
                            read.bytes()
                        } else {
                            read.bytes() / RING * rows
                        };
                        assert_eq!(wrote.bytes(), part, "{}", r.name);
                        assert!(!read.overlaps(span(&rb, r, true, o, parity)));
                        pairs += 1;
                    }
                    if r.guid == "gaudium_gdn_f32r" {
                        // The key and decay rings are written by the layer's
                        // prep and gate, which the recurrence also reads live.
                        for (ring, live) in [(6, 2), (8, 4)] {
                            let read = span(&rb, r, false, ring, parity);
                            let wrote = wb.tensor(w.inputs[live].name, !parity).unwrap();
                            assert_eq!(read.address(), wrote.address());
                            assert_eq!(wrote.bytes(), read.bytes() / RING * rows);
                            assert!(!read.overlaps(span(&rb, r, false, live, parity)));
                            pairs += 1;
                        }
                    }
                }
            }
            assert_eq!(pairs, 2 * (30 * 5 + 1));
            // Controls and caches do not move with the parity or the width.
            for name in ["cursor", "a_in", "sp_rp_first", "a_out", "cursor_out"] {
                let at = rb.tensor(name, false).unwrap();
                assert_eq!(at, rb.tensor(name, true).unwrap());
                assert_eq!(at, wb.tensor(name, true).unwrap());
                assert_eq!(at.bytes(), 4);
            }
            for l in (3..40).step_by(4) {
                for cache in ["kcache", "vcache", "ikcache", "ibcache"] {
                    let name = format!("L{l}_{cache}");
                    let at = rb.tensor(&name, false).unwrap();
                    assert_eq!(at, wb.tensor(&name, true).unwrap());
                    assert_eq!(at, rb.plain(&name, true).unwrap());
                }
            }
        }
        // A plain row leaves each state where the first replay step reads row 0.
        for node in reader.graph.node_io_views() {
            let i = match node.guid {
                "gaudium_gdn_prep" => 2,
                "gaudium_gdn_f32r" => 0,
                "gaudium_ple_conv" => 3,
                _ => continue,
            };
            let name = node.inputs[i].name;
            let out = format!("{}_out", name.strip_suffix("_in").unwrap());
            for parity in [false, true] {
                let read = rb.tensor(name, parity).unwrap();
                let plain = rb.plain(&out, !parity).unwrap();
                assert_eq!(read.address(), plain.address(), "{name}");
                let rows = if i == 0 { 1 } else { RING };
                assert_eq!(read.bytes(), plain.bytes() * rows, "{name}");
            }
        }
    }
}

// A value model of the stateful kernels. Every read and write goes through
// the bound operand of the real graph node, so a wrong side, slot, cursor
// or ring row changes the result. One number stands for one row of a tensor.
type Memory = HashMap<(u64, u64), u64>;

fn mix(a: u64, b: u64) -> u64 {
    (a.rotate_left(17) ^ b)
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(0x2545_f491_4f6c_dd1d)
}
fn conv(history: u64, x: u64) -> u64 {
    mix(history, x)
}
fn key(history: u64) -> u64 {
    mix(history, 1)
}
fn decay(x: u64) -> u64 {
    mix(x, 2)
}
fn delta(s: u64, k: u64, x: u64) -> u64 {
    mix(mix(s, k), x)
}
fn update(s: u64, k: u64, d: u64, g: u64) -> u64 {
    mix(mix(mix(s, g), k), d)
}
fn read(m: &Memory, at: Span, row: u64) -> u64 {
    // An unwritten row is noise, never a usable default.
    *m.get(&(at.address(), row))
        .unwrap_or(&mix(at.address(), row ^ 0xdead))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stage {
    Ple,
    Prep,
    Gate,
    Recurrence,
    Attention,
}

fn stages(plan: &RowsPlan) -> Vec<(Stage, NodeIoView<'_>)> {
    plan.graph
        .node_io_views()
        .into_iter()
        .filter_map(|n| {
            let stage = match n.guid {
                "gaudium_ple_conv" => Stage::Ple,
                "gaudium_gdn_prep" => Stage::Prep,
                "gaudium_gdn_gate" => Stage::Gate,
                "gaudium_gdn_f32r" => Stage::Recurrence,
                "gaudium_attn_prep" => Stage::Attention,
                _ => return None,
            };
            Some((stage, n))
        })
        .collect()
}

/// One token at a time, with plain variables: the meaning of the model.
struct Reference {
    order: Vec<Stage>,
    state: Vec<u64>,
    caches: Vec<Vec<u64>>,
    sums: Vec<u64>,
    /// First recurrent state before each position.
    base: Vec<u64>,
    out: Vec<u64>,
}

impl Reference {
    fn new(order: &[Stage]) -> Self {
        Self {
            state: (0..order.len() as u64).map(|i| mix(i, 7)).collect(),
            caches: vec![vec![]; order.len()],
            sums: vec![5; order.len()],
            order: order.to_vec(),
            base: vec![],
            out: vec![],
        }
    }

    fn token(&mut self, x: u64) {
        let pos = self.out.len() as u64;
        let (mut h, mut k, mut g) = (x, 0, 0);
        let first = self.order.iter().position(|&s| s == Stage::Recurrence);
        self.base.push(self.state[first.unwrap()]);
        for (i, &stage) in self.order.iter().enumerate() {
            let s = &mut self.state[i];
            match stage {
                Stage::Ple => {
                    *s = conv(*s, h);
                    h = mix(*s, h);
                }
                Stage::Prep => {
                    *s = conv(*s, h);
                    k = key(*s);
                }
                Stage::Gate => g = decay(h),
                Stage::Recurrence => {
                    let d = delta(*s, k, h);
                    *s = update(*s, k, d, g);
                    h = mix(*s, h);
                }
                Stage::Attention => {
                    let value = mix(h, pos);
                    self.caches[i].push(value);
                    self.sums[i] = mix(self.sums[i], value);
                    h = mix(h, self.sums[i]);
                }
            }
        }
        self.out.push(h);
    }
}

/// The stateful nodes of one width, with the input and output operands of
/// the real graph bound at both parities.
struct Step {
    rows: u64,
    nodes: Vec<(Stage, [(Vec<Span>, Vec<Span>); 2])>,
}

impl Step {
    fn new(plan: &RowsPlan) -> Self {
        let b = bind(plan);
        let nodes = stages(plan)
            .into_iter()
            .map(|(stage, node)| {
                let at = [false, true].map(|parity| {
                    let bound = |i| span(&b, &node, false, i, parity);
                    let written = |i| span(&b, &node, true, i, parity);
                    (
                        (0..node.inputs.len()).map(bound).collect(),
                        (0..node.outputs.len()).map(written).collect(),
                    )
                });
                (stage, at)
            })
            .collect();
        Self {
            rows: plan.rows,
            nodes,
        }
    }

    /// The reference arithmetic over the bound operands of one packed step.
    fn launch(&self, parity: bool, m: &mut Memory, ids: &[u64]) -> Vec<u64> {
        self.launch_with_commit(parity, m, ids, false).0
    }

    // Also report the number of replayed rows and delta stores per layer.
    fn launch_with_commit(
        &self,
        parity: bool,
        m: &mut Memory,
        ids: &[u64],
        commit_capable: bool,
    ) -> (Vec<u64>, u64, u64) {
        let rows = self.rows;
        assert_eq!(ids.len() as u64, rows);
        let mut h = ids.to_vec();
        let mut first_gdn_stats = None;
        for (stage, at) in &self.nodes {
            let (input, output) = &at[usize::from(parity)];
            match stage {
                Stage::Ple => {
                    let slot = read(m, input[5], 0);
                    assert!(slot < RING);
                    let mut s = read(m, input[3], slot);
                    for (t, h) in h.iter_mut().enumerate() {
                        s = conv(s, *h);
                        m.insert((output[1].address(), t as u64), s);
                        *h = mix(s, *h);
                    }
                }
                Stage::Prep => {
                    let slot = read(m, input[4], 0);
                    assert!(slot < RING);
                    let mut s = read(m, input[2], slot);
                    for (t, &h) in h.iter().enumerate() {
                        s = conv(s, h);
                        m.insert((output[1].address(), t as u64), key(s));
                        m.insert((output[4].address(), t as u64), s);
                    }
                }
                Stage::Gate => {
                    for (t, &h) in h.iter().enumerate() {
                        m.insert((output[0].address(), t as u64), decay(h));
                    }
                }
                Stage::Recurrence => {
                    let slot = read(m, input[9], 0);
                    let cur = read(m, input[10], 0) as i32;
                    let raw_first = read(m, input[11], 0) as i32;
                    let (first, commit_n) = if commit_capable {
                        decode_rp_control(raw_first, rows as usize)
                    } else {
                        (raw_first, 0)
                    };
                    let replayed = if cur == first { 0 } else { slot + 1 };
                    assert!(replayed <= RING);
                    let mut s = read(m, input[0], 0);
                    for r in 0..replayed {
                        let (k, d, g) = (
                            read(m, input[6], r),
                            read(m, input[7], r),
                            read(m, input[8], r),
                        );
                        s = update(s, k, d, g);
                    }
                    let write_dr = commit_n == 0;
                    let mut dr_writes = 0u64;
                    if commit_n == 0 {
                        m.insert((output[1].address(), 0), s);
                    }
                    for (t, h) in h.iter_mut().enumerate() {
                        let (k, g) = (read(m, input[2], t as u64), read(m, input[4], t as u64));
                        let d = delta(s, k, *h);
                        s = update(s, k, d, g);
                        if write_dr {
                            m.insert((output[2].address(), t as u64), d);
                            dr_writes += 1;
                        } else {
                            // Poison unwritten deltas to detect stale replays.
                            m.insert(
                                (output[2].address(), t as u64),
                                mix(0xbad0_d00d, output[2].address() ^ t as u64),
                            );
                        }
                        if commit_n > 0 && t + 1 == commit_n {
                            m.insert((output[1].address(), 0), s);
                        }
                        *h = mix(s, *h);
                    }
                    first_gdn_stats.get_or_insert((replayed, dr_writes));
                }
                Stage::Attention => {
                    let cursor = read(m, input[7], 0);
                    assert!(cursor + rows <= 4096);
                    let cache = output[1].address();
                    for (t, &h) in h.iter().enumerate() {
                        let pos = cursor + t as u64;
                        m.insert((cache, pos), mix(h, pos));
                    }
                    let mut acc = (0..cursor).fold(5u64, |a, p| mix(a, m[&(cache, p)]));
                    for (t, h) in h.iter_mut().enumerate() {
                        acc = mix(acc, m[&(cache, cursor + t as u64)]);
                        *h = mix(*h, acc);
                    }
                }
            }
        }
        let (replayed, dr_writes) = first_gdn_stats.unwrap();
        (h, replayed, dr_writes)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Host {
    /// Alternate the parity per step, pass the accepted row, keep the first cursor.
    Correct,
    /// Take the parity from the token position, as the one-row path does.
    PositionParity,
    /// Always resume from row 0.
    StaleSlot,
    /// Move the first cursor with every step, so nothing is replayed.
    NoReplay,
}

const PROMPT: u64 = 9;
const TOKENS: u64 = 160;
// The last plain row wrote its state at the parity of its position.
const PLAIN: bool = (PROMPT - 1) % 2 == 1;

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *seed >> 33
}

struct Bench {
    steps: Vec<Step>,
    order: Vec<Stage>,
    /// Where the last plain row left each state, or the cache of the stage.
    seeds: Vec<Option<u64>>,
    cursor: u64,
    slot: u64,
    first: u64,
}

impl Bench {
    fn new() -> Self {
        let plans = plans();
        let steps: Vec<_> = plans.iter().map(Step::new).collect();
        let order: Vec<_> = steps[0].nodes.iter().map(|n| n.0).collect();
        for s in &steps {
            assert_eq!(order, s.nodes.iter().map(|n| n.0).collect::<Vec<_>>());
        }
        let b = bind(&plans[0]);
        let seeds = stages(&plans[0])
            .iter()
            .map(|(stage, node)| {
                let state = |slot: usize| {
                    let name = node.inputs[slot].name.strip_suffix("_in").unwrap();
                    Some(b.plain(&format!("{name}_out"), PLAIN).unwrap().address())
                };
                match stage {
                    Stage::Ple => state(3),
                    Stage::Prep => state(2),
                    Stage::Recurrence => state(0),
                    Stage::Attention => Some(span(&b, node, true, 1, false).address()),
                    Stage::Gate => None,
                }
            })
            .collect();
        let control = |name: &str| b.tensor(name, false).unwrap().address();
        Self {
            order,
            seeds,
            cursor: control("cursor"),
            slot: control("a_in"),
            first: control("sp_rp_first"),
            steps,
        }
    }

    /// Decode with random widths and accepted counts. Returns the first
    /// position whose accepted row differs from the one-token reference.
    fn decode(&self, widths: &[usize], host: Host, mut seed: u64) -> Option<u64> {
        let ids: Vec<u64> = (0..TOKENS).map(|i| mix(i, 11)).collect();
        let mut reference = Reference::new(&self.order);
        let mut m = Memory::new();
        for &x in &ids[..PROMPT as usize] {
            reference.token(x);
        }
        for (i, at) in self.seeds.iter().enumerate() {
            match (self.order[i], at) {
                (Stage::Attention, Some(cache)) => {
                    for (pos, &v) in reference.caches[i].iter().enumerate() {
                        m.insert((*cache, pos as u64), v);
                    }
                }
                (_, Some(state)) => {
                    m.insert((*state, 0), reference.state[i]);
                }
                _ => {}
            }
        }
        for &x in &ids[PROMPT as usize..] {
            reference.token(x);
        }
        let recurrence = self.order.iter().position(|&s| s == Stage::Recurrence)?;

        m.insert((self.first, 0), PROMPT);
        let (mut cursor, mut slot, mut parity) = (PROMPT, 0, !PLAIN);
        while cursor + RING < TOKENS {
            let step = &self.steps[widths[lcg(&mut seed) as usize % widths.len()]];
            let accepted = lcg(&mut seed) % step.rows;
            // Row 0 is the last emitted token. Drafts are right up to the accepted row.
            let rows: Vec<u64> = (0..step.rows)
                .map(|t| ids[(cursor + t) as usize] ^ u64::from(t > accepted))
                .collect();
            m.insert((self.cursor, 0), cursor);
            m.insert(
                (self.slot, 0),
                if host == Host::StaleSlot { 0 } else { slot },
            );
            if host == Host::NoReplay {
                m.insert((self.first, 0), cursor);
            }
            if host == Host::PositionParity {
                parity = cursor % 2 == 1;
            }
            let out = step.launch(parity, &mut m, &rows);
            for t in 0..=accepted {
                if out[t as usize] != reference.out[(cursor + t) as usize] {
                    return Some(cursor + t);
                }
            }
            // The stored base state is the state before this step's rows: a
            // plain row cannot continue from it once a row was accepted.
            if host == Host::Correct {
                let base = step.nodes[recurrence].1[usize::from(parity)].1[1];
                let stored = read(&m, base, 0);
                assert_eq!(stored, reference.base[cursor as usize]);
                assert_ne!(stored, reference.base[(cursor + accepted + 1) as usize]);
            }
            (cursor, slot, parity) = (cursor + accepted + 1, accepted, !parity);
        }
        None
    }
}

#[test]
fn accepted_rows_match_one_token_decode_at_random_widths_and_accepts() {
    let bench = Bench::new();
    for seed in 0..16 {
        assert_eq!(
            bench.decode(&[0, 1, 2, 3], Host::Correct, seed),
            None,
            "seed {seed}"
        );
        // One width at a time, including the one-row replay form of a plain token.
        for width in 0..WIDTHS.len() {
            assert_eq!(
                bench.decode(&[width], Host::Correct, seed),
                None,
                "seed {seed}"
            );
        }
    }
}

#[test]
fn a_wrong_parity_slot_or_first_cursor_changes_accepted_rows() {
    let bench = Bench::new();
    for host in [Host::PositionParity, Host::StaleSlot, Host::NoReplay] {
        for seed in 0..16 {
            assert!(
                bench.decode(&[0, 1, 2, 3], host, seed).is_some(),
                "{host:?} {seed}"
            );
            assert!(bench.decode(&[2], host, seed).is_some(), "{host:?} {seed}");
        }
    }
    // One row per step never accepts a draft. Its position parity is the
    // step parity and its slot is always 0, but its row must still be replayed.
    assert_eq!(bench.decode(&[0], Host::StaleSlot, 1), None);
    assert_eq!(bench.decode(&[0], Host::PositionParity, 1), None);
    assert!(bench.decode(&[0], Host::NoReplay, 1).is_some());
}

#[test]
#[ignore = "host only, requires GAUDIUM_KERNELS with the release objects"]
fn release_objects_authenticate_and_require_the_expected_vlm_mode() {
    let dir = PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
    let hbm = Arena::hbm(MODEL, 128 << 30).unwrap().backing();
    let code = hbm
        .subspan(hbm.bytes() - KERNEL_BYTES, KERNEL_BYTES)
        .unwrap();
    let owned = [hbm, Arena::sram(SRAM_BYTES).unwrap().backing()];
    // The SDK also admits the long-context views and the short last score box.
    let long = [(8, 33), (1, 256), (8, 256), (64, 256)]
        .map(|(rows, chunks)| RowsPlan::build_ctx(&spec_35b(), rows, chunks * 4096).unwrap());
    for plan in plans().into_iter().chain(long) {
        for (guid, (p, args)) in cases(&plan) {
            if guid == "gaudium_gdn_f32r" && prefill_commit_width(plan.rows) {
                let commit = contract_with_mode(&guid, plan.rows, true).unwrap();
                let elf = experts::object(&dir, commit.file).unwrap();
                let k = experts::checked(&elf, commit.file, commit.spec).unwrap();
                assert!(!k.needs_h6() && !k.small_vlm());
                assert!(!k
                    .launch(
                        &owned,
                        code,
                        &args,
                        commit.scalars,
                        commit.space,
                        Cache::Prefetch
                    )
                    .unwrap()
                    .small_vlm());
            }
            let data = experts::object(&dir, p.file).unwrap();
            let program = experts::checked(&data, p.file, p.spec).unwrap();
            let h6 = !matches!(
                guid.as_str(),
                "gaudium_gdn_f32r"
                    | "gaudium_qsa_score"
                    | "gaudium_qsa_select"
                    | "gaudium_qsa_gather"
                    | "gaudium_qsa_sp_softmax"
                    | "gaudium_accept_t"
            );
            assert_eq!(program.needs_h6(), h6, "{guid}");
            assert_eq!(program.small_vlm(), h6, "{guid}");
            let launch = program.launch(&owned, code, &args, p.scalars, p.space, Cache::Prefetch);
            if h6 {
                assert!(matches!(launch, Err(PacketError::Sync)));
            } else {
                assert!(!launch.unwrap().small_vlm());
            }
        }
    }
}

#[test]
fn only_full_prompt_uses_the_two_panel_post_kernel() {
    for t in [1, 2, 4, 8, 16, 32, 64] {
        let p = super::contract("gaudium_gdn_post", t).unwrap();
        assert_eq!(
            p.file,
            if t == 64 {
                "gdn_postdp_k16r2s_gaudi2.o"
            } else {
                "gdn_postd_k16r2s_gaudi2.o"
            }
        );
    }
}

mod commit;

#[test]
fn sixteen_row_replay_contracts_fit_24_cores_and_keep_widths_unchanged() {
    // WIDTHS stays unchanged so DFlash2 does not gain a 16-row panel.
    assert!(!WIDTHS.contains(&16));
    assert!(RowsPlan::build(&spec_35b(), 16).is_err());

    let guids = [
        ("gaudium_gdn_prep", [64, 1], [4, 1], 16u32),
        ("gaudium_gdn_gate", [1, 1], [1, 1], 1),
        ("gaudium_gdn_f32r", [32, 1], [2, 1], 16),
        ("gaudium_gdn_post", [32, 1], [2, 1], 16),
        ("gaudium_ple_gate", [4, 16], [4, 1], 16),
        ("gaudium_ple_conv", [64, 1], [4, 1], 16),
        ("gaudium_attn_prep", [18, 1], [1, 1], 18),
        ("gaudium_qsa_prep", [16, 1], [1, 1], 16),
        ("gaudium_qsa_score", [1, 16], [1, 1], 16),
        ("gaudium_qsa_select", [16, 1], [1, 1], 16),
        ("gaudium_qsa_gather", [16, 3], [2, 1], 24),
        ("gaudium_qsa_sp_softmax", [256, 1], [16, 1], 16),
        ("gaudium_qsa_sp_out", [128, 2], [16, 1], 16),
        ("gaudium_attn_post_f32", [16, 1], [1, 1], 16),
        ("gaudium_accept_t", [1, 1], [1, 1], 1),
    ];
    for (guid, grid, bx, want_boxes) in guids {
        let p = contract(guid, 16).unwrap();
        assert_eq!(p.space.grid, [grid[0], grid[1], 1, 1, 1], "{guid}");
        assert_eq!(p.space.box_size, [bx[0], bx[1], 1, 1, 1], "{guid}");
        assert_eq!(p.space.base, [0; 5], "{guid}");
        assert_eq!(p.space.first_tpc, 0, "{guid}");
        let mut count = 1u32;
        for (dim, width) in p.space.grid.into_iter().zip(p.space.box_size) {
            assert_eq!(dim % width, 0, "{guid}");
            count *= dim / width;
        }
        assert_eq!(count, want_boxes, "{guid}");
        assert!((1..=24).contains(&count), "{guid}");
    }
    assert_eq!(contract("gaudium_qsa_gather", 16).unwrap().scalars, [16, 0, 512, 3, 12]);
    assert_eq!(contract("gaudium_ple_gate", 16).unwrap().scalars, [2048, 0x3cb5_04f3]);

    // Check ple_gate exact operand validation at 16 rows and rejection of bad views/grids.
    let ple = contract("gaudium_ple_gate", 16).unwrap();
    let mut arena = Arena::hbm(MODEL, 1 << 24).unwrap();
    let make = |arena: &mut Arena, dims: &[u32]| {
        let bytes = 2 * dims.iter().copied().map(u64::from).product::<u64>();
        Tensor::dense(arena.persistent(bytes, 128).unwrap(), dims).unwrap()
    };
    let args = vec![
        make(&mut arena, &[8192, 16]),
        make(&mut arena, &[8192, 16]),
        make(&mut arena, &[2048, 16]),
        make(&mut arena, &[8192, 16]),
    ];
    (ple.spec.validate)(&args, ple.scalars, &ple.space).unwrap();
    let mut bad_space = ple.space;
    bad_space.box_size[0] = 1;
    assert!((ple.spec.validate)(&args, ple.scalars, &bad_space).is_err());
    let mut bad_args = args.clone();
    bad_args[0].size[1] = 32;
    assert!((ple.spec.validate)(&bad_args, ple.scalars, &ple.space).is_err());
}

#[test]
#[ignore = "host only, requires GAUDIUM_KERNELS with the release objects"]
fn sixteen_row_release_objects_authenticate_and_match_vlm_mode() {
    let dir = PathBuf::from(std::env::var_os("GAUDIUM_KERNELS").unwrap());
    let guids = [
        "gaudium_gdn_prep",
        "gaudium_gdn_gate",
        "gaudium_gdn_f32r",
        "gaudium_gdn_post",
        "gaudium_ple_gate",
        "gaudium_ple_conv",
        "gaudium_attn_prep",
        "gaudium_qsa_prep",
        "gaudium_qsa_score",
        "gaudium_qsa_select",
        "gaudium_qsa_gather",
        "gaudium_qsa_sp_softmax",
        "gaudium_qsa_sp_out",
        "gaudium_attn_post_f32",
        "gaudium_accept_t",
    ];
    for guid in guids {
        let p = contract(guid, 16).unwrap();
        let data = experts::object(&dir, p.file).unwrap();
        let program = experts::checked(&data, p.file, p.spec).unwrap();
        let h6 = !matches!(
            guid,
            "gaudium_gdn_f32r"
                | "gaudium_qsa_score"
                | "gaudium_qsa_select"
                | "gaudium_qsa_gather"
                | "gaudium_qsa_sp_softmax"
                | "gaudium_accept_t"
        );
        assert_eq!(program.needs_h6(), h6, "{guid}");
        assert_eq!(program.small_vlm(), h6, "{guid}");
    }
}

#[test]
fn ring_four_replay_contracts_guard_two_slot_widths_and_ring_extents() {
    for bad_ring in [0, 1, 2, 3, 5, 8, 16, 32, 128] {
        assert!(super::contract_ring("gaudium_gdn_f32r", 4, bad_ring).is_none());
    }
    for bad_rows in [0, 2, 3, 5, 8, 32, 64] {
        assert!(super::contract_ring("gaudium_gdn_f32r", bad_rows, 4).is_none());
    }
    let spec = spec_35b();
    for slot_rows in [1u64, 4u64] {
        let plan = RowsPlan::build_two_slot_replay(&spec, slot_rows).unwrap();
        let hbm = Arena::hbm(MODEL, 128 << 30).unwrap().backing();
        let model = hbm.subspan(0, plan.layout.bytes()).unwrap();
        let scratch = hbm.subspan(SLAB, plan.scratch_bytes).unwrap();
        let bindings = plan.bind(model, scratch).unwrap();
        let mut checked = 0usize;
        for node in plan.graph.node_io_views() {
            if crate::core::lanes::slot_bound(node.name).is_none() {
                continue;
            }
            let Some(p) = super::contract_ring(node.guid, slot_rows, 4) else {
                assert!(
                    matches!(node.guid, "argmax_fwd_bf16" | "gemm" | "batch_gemm")
                        && !sequence(node.guid),
                    "missing ring=4 contract for {} ({})",
                    node.name,
                    node.guid
                );
                continue;
            };
            let fields = node.inputs.iter().chain(&node.outputs);
            for parity in [false, true] {
                let args: Vec<_> = fields
                    .clone()
                    .map(|t| {
                        let span = bindings.tensor(t.name, parity).unwrap();
                        let dims: Vec<_> = t.dims.iter().map(|&d| u32::try_from(d).unwrap()).collect();
                        Tensor::dense(span, &dims).unwrap()
                    })
                    .collect();
                (p.spec.validate)(&args, p.scalars, &p.space)
                    .unwrap_or_else(|e| panic!("ring=4 {}: {e}", node.name));
                // A ring-64 contract must refuse ring-4 buffers on ring-indexed kernels.
                if matches!(
                    node.guid,
                    "gaudium_gdn_prep" | "gaudium_gdn_f32r" | "gaudium_ple_conv"
                ) {
                    let ring64 = super::contract(node.guid, slot_rows).unwrap();
                    assert!((ring64.spec.validate)(&args, ring64.scalars, &ring64.space).is_err());
                }
            }
            checked += 1;
        }
        // Two slots * (30 GDN * 3 + 1 PLE conv + 10 QSA * 8 + 1 accept) = 344 slot nodes.
        assert_eq!(checked, 2 * (30 * 3 + 1 + 10 * 8 + 1));
    }
}

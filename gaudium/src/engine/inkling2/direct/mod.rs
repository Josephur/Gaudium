//! Direct-SCAL engine for the Inkling 2 decoders (#425).
//!
//! Direct runs the graphs the graph-compiler path builds from the one model description in
//! `inkling2.rs`: [`lower`] maps every node to a pinned TPC text or an MME product, [`bind`] gives
//! every buffer its device address and derives the DAG edges from the bytes each operation reads
//! and writes. Nothing here depends on a model name; widths, head counts and expert formats come
//! from the checkpoint's description.

pub(crate) mod banks;
pub(crate) mod bind;
pub mod cli;
pub(crate) mod draft;
pub(crate) mod fuse;
pub(crate) mod image;
pub(crate) mod kernels;
mod lanes;
mod pace;
pub(crate) mod pages;
pub(crate) mod lower;
pub(crate) mod plan;
pub(crate) mod program;
pub(crate) mod prompt;
pub(crate) mod reuse;
pub(crate) mod runtime;
mod taps;
pub mod worker;

#[cfg(test)]
pub(crate) fn default_spec_info_for_test() -> Option<crate::engine::shared::spec::SpecInfo> {
    worker::drafter_spec_info(draft::COUNTS.to_vec())
}

#[cfg(test)]
mod tests {
    use super::runtime::{self, PromptKey};
    use super::{bind, kernels, lower, plan, program};
    use crate::engine::direct_experts::{pieces, routes::{Routes, ROUTE_ARENA}, Step};
    use crate::engine::direct_schedule::StepOrder;
    use crate::engine::inkling2::{
        build_embed_graph_ir as build_embed_graph, build_final_graph_ir as build_final_graph,
        build_head_graph_ir as build_head_graph, packer::IkExpertFmt, tests::mini,
        try_build_app_graph_ir as try_build_app_graph,
        try_build_step_graph_ir as try_build_step_graph, IkDims, IK_CHUNK,
    };
    use crate::graph::GraphBuilder;
    use g2cf_exec::{arena::Arena, packets::dag::Operation, tpc::Operand};
    use std::collections::BTreeMap;

    pub(super) fn routed(rows: u64) -> IkDims {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        IkDims::from_spec(&mini(), rows).unwrap().with_routed(true, fmts).with_pieces()
    }

    #[derive(Default, Debug)]
    pub(super) struct Count {
        ops: usize,
        tpc: usize,
        mme: usize,
        pub tiles: u64,
        edges: usize,
        widest_wait: usize,
        scratch: u64,
    }

    /// Lowers `g`, binds it on a fake HBM range and builds every operation as the runtime would:
    /// every MME descriptor and every TPC launch's contract (element kinds, dense views, disjoint
    /// outputs, at most 24 cores).
    fn check(g: &GraphBuilder) -> Count {
        check_lowered(&lower::lower(g).unwrap_or_else(|e| panic!("{}: {e}", g.recipe_name())))
    }

    pub(super) fn check_lowered(l: &lower::Lowered) -> Count {
        let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
        let mut persistent = BTreeMap::new();
        for b in l.buffers.iter().filter(|b| b.persistent) {
            persistent.insert(b.name.clone(), arena.persistent(b.bytes, bind::ALIGN).unwrap());
        }
        let (_, need) = bind::scratch(l).unwrap();
        let area = arena.persistent(need.max(bind::ALIGN), bind::ALIGN).unwrap();
        let spans = bind::spans(l, &persistent, area).unwrap();
        let mut c = Count { ops: l.ops.len(), scratch: need, ..Default::default() };
        for op in &l.ops {
            match &op.work {
                lower::Work::Tpc(call) => {
                    c.tpc += 1;
                    let def = &kernels::DEFS[call.kernel as usize];
                    let t = bind::tensors(op, &spans).unwrap();
                    assert_eq!(t.len(), def.operands.len(), "{}", op.node);
                    let kinds: Vec<Operand> = op
                        .inputs
                        .iter()
                        .map(|v| Operand::Input(kernels::element(v.dtype).unwrap()))
                        .chain(op.outputs.iter().map(|v| Operand::Output(kernels::element(v.dtype).unwrap())))
                        .collect();
                    assert_eq!(kinds, def.operands, "{} ({})", op.node, def.file);
                    assert_eq!(call.scalars.len(), def.scalars, "{}", op.node);
                    (def.validate)(&t, &call.scalars, &call.space).unwrap_or_else(|e| panic!("{}: {e:?}", op.node));
                }
                lower::Work::Matrix(_) | lower::Work::Values(_) => {
                    if let lower::Work::Values(v) = op.work {
                        // what reads the parts names the elements the products store, half of a shared one, and no other
                        let joint = v.attend.joint(v.t);
                        let reads = |o: &&lower::Op| o.inputs.iter().any(|i| i.meets(&op.outputs[0]));
                        for o in l.ops.iter().filter(reads) {
                            let parts = bind::tensors(o, &spans).unwrap()[0];
                            assert_eq!(parts.buffer, bind::view(&spans, &op.outputs[0]).unwrap(), "{}", o.node);
                            let elements: u64 = parts.size.iter().map(|&n| u64::from(n)).product();
                            assert_eq!(elements, 128 * v.attend.rows(v.t) * v.pages * (joint / 2).max(1), "{}", o.node);
                            assert_eq!(parts.size[3], if joint > 1 { 2 } else { 1 }, "{}", o.node);
                        }
                    }
                    let views: Vec<_> = op.inputs.iter().chain(&op.outputs).map(|o| bind::view(&spans, o).unwrap()).collect();
                    let ops = lower::matrices(op, &views).unwrap();
                    c.mme += ops.len();
                    for o in ops {
                        let tiles = lower::tiles(&o);
                        assert!(tiles > 0 && tiles <= lower::MAX_TILES, "{}: {tiles} tiles", op.node);
                        c.tiles += u64::from(tiles);
                    }
                }
                // (their programs are checked with the parts of the application they belong to)
                lower::Work::Pages(_) => {}
                lower::Work::Experts(e) => {
                    let storage = arena.persistent(1 << 20, bind::ALIGN).unwrap();
                    let steps = e.steps(op, &spans, storage, 0).unwrap();
                    assert_eq!(steps.len(), e.pass.steps());
                    c.tpc += steps.iter().filter(|(s, _)| matches!(s, Step::Kernel(..))).count();
                    c.mme += steps.iter().filter(|(s, _)| matches!(s, Step::Routed(..))).count();
                    c.tiles += u64::from(e.pass.descriptors());
                }
                lower::Work::Steer { rows, slots } => {
                    c.tpc += 1;
                    let def = &crate::engine::direct_steer::STEER_KERNEL;
                    let t = bind::tensors(op, &spans).unwrap();
                    assert_eq!(t.len(), def.operands.len(), "{}", op.node);
                    let space = crate::engine::direct_steer::steer_space(rows / slots, *slots).unwrap();
                    (def.validate)(&t, &[], &space).unwrap_or_else(|e| panic!("{}: {e:?}", op.node));
                }
            }
        }
        let edges = bind::edges(l, &spans).unwrap();
        c.edges = edges.iter().map(Vec::len).sum();
        c.widest_wait = edges.iter().map(Vec::len).max().unwrap_or(0);
        c
    }

    #[test]
    fn the_mini_decode_step_lowers_whole() {
        for (nch, fp8) in [(1, false), (4, false), (1, true)] {
            let d = routed(1).with_fp8_banks(fp8);
            let g = try_build_step_graph(&d, nch * IK_CHUNK, nch, 1, &[]).unwrap();
            check(&g);
            let c = check_lowered(&plan::step_lower(&g).unwrap());
            eprintln!("step nch={nch}: {c:?}");
            assert!(c.ops > 0 && c.tpc > 0 && c.mme > 0);
            // Every tensor of the step is named, so a dump finds them all; a request's step has the most of
            // them in its scratch, and does the same.
            assert_eq!(c.scratch, 0);
            let p = plan::Plan { max_ctx: nch * IK_CHUNK, ..Default::default() };
            let l = plan::lane_lower(&d, &p, nch, 1).unwrap();
            assert!(check_lowered(&l).scratch > 0);
            let does = |l: &lower::Lowered| l.ops.iter().map(|o| (o.node.clone(), o.work.clone())).collect::<Vec<_>>();
            assert_eq!(does(&l), does(&plan::step_lower(&g).unwrap()));
        }
    }

    /// Every context up to the model's 1,048,576 positions lowers.
    #[test]
    fn a_step_takes_one_value_product_for_a_page_of_any_context() {
        let (mut last, mut first) = (0, None);
        let d = routed(1);
        for max_ctx in [1, 16, 64, 128, 129, 200, 256].map(|n| n * IK_CHUNK) {
            let nch = plan::chunks(&d, max_ctx);
            let l = plan::step_lower(&try_build_step_graph(&d, max_ctx, nch, 1, &[]).unwrap()).unwrap();
            let most = *program::launches_per_application(&l).unwrap().values().max().unwrap();
            eprintln!("{max_ctx} positions: at most {most} launches in one application");
            // a score product for each head of a page, one value product, and what does not grow with the context
            let own = most as u64 - (d.nkv + 1) * nch;
            assert_eq!(*first.get_or_insert(own), own, "launches beside the products of {nch} pages");
            assert!(most > last);
            last = most;
        }
    }

    /// The step of several lanes: every operation over the caches of a lane is one of that lane's own
    /// step, over the same rows; what they share are the operations of a step that wide.
    #[test]
    fn a_step_of_several_lanes_lowers_to_the_operations_of_one() {
        let d = routed(8);
        let one = |t| plan::step_lower(&try_build_step_graph(&d, 4 * IK_CHUNK, 2, t, &[]).unwrap()).unwrap();
        for (lanes, t) in [(2, 1), (4, 1), (2, 4), (4, 2)] {
            let l = plan::step_lower(&super::super::try_build_lanes_step_graph(&d, 4 * IK_CHUNK, 2, t, lanes).unwrap()).unwrap();
            eprintln!("{lanes} lanes of {t} rows: {:?}", check_lowered(&l));
            let (alone, wide) = (one(t), one(t * lanes as u64));
            let of = |l: &lower::Lowered, name: &str| l.ops.iter().find(|o| o.node == name).unwrap_or_else(|| panic!("no {name}")).clone();
            for op in &l.ops {
                let same = |o: &lower::Op| {
                    let shape = |v: &[lower::Operand]| v.iter().map(|v| (v.dims.clone(), v.dtype)).collect::<Vec<_>>();
                    assert_eq!((shape(&op.inputs), shape(&op.outputs)), (shape(&o.inputs), shape(&o.outputs)), "{}", op.node);
                    assert_eq!(op.work, o.work, "{}", op.node);
                };
                let node = op.node.replace("embed_gather_s", "s_embed_gather").trim_start_matches("s_").to_string();
                match node.strip_prefix('s').and_then(|n| n.split_once('_')) {
                    Some((j, rest)) if j.parse::<usize>().is_ok_and(|j| j < lanes) => same(&of(&alone, rest)),
                    _ if node.starts_with("embed_gather") => same(&of(&alone, "embed_gather")),
                    _ => same(&of(&wide, &node)),
                }
            }
            // no two operations write the same bytes, and the caches of the lanes are apart
            let outs: Vec<&lower::Operand> = l.ops.iter().flat_map(|o| &o.outputs).collect();
            assert!(outs.iter().enumerate().all(|(i, v)| outs[..i].iter().all(|w| !w.meets(v))));
            let rings = l.buffers.iter().filter(|b| b.name.ends_with("_A7_kring")).count();
            assert_eq!(rings, lanes);
        }
    }

    /// The drafter's graphs, and the step over the rows of one block.
    #[test]
    fn the_drafter_graphs_lower_whole() {
        use super::draft;
        for nch in [1, 4] {
            let max_ctx = 4 * IK_CHUNK;
            let d = draft::tests::drafting(false);
            let g = draft::geom(&d, max_ctx, plan::MAX_TILE).unwrap().unwrap();
            eprintln!("block nch={nch}: {:?}", check_lowered(&draft::block(&g, nch, g.c.block, 1).unwrap()));
            for rows in draft::COUNTS.map(|n| n + 1) {
                let l = plan::step_lower(&try_build_step_graph(&d, max_ctx, nch, rows, &[]).unwrap()).unwrap();
                eprintln!("check of {rows} rows nch={nch}: {:?}", check_lowered(&l));
            }
            for t in [1, 2, 4, 8, 256, plan::MAX_TILE] {
                eprintln!("context T={t}: {:?}", check_lowered(&draft::context(&g, t).unwrap()));
            }
        }
    }

    #[test]
    fn the_mini_prompt_graphs_lower_whole() {
        for (t, fp8) in [(256, false), (plan::MAX_TILE, false), (plan::MAX_TILE, true)] {
            let d = routed(t).with_fp8_banks(fp8);
            for g in [build_embed_graph(&d, t, &[]), build_final_graph(&d, t, &[]), build_head_graph(&d, &[])] {
                eprintln!("{}: {:?}", g.recipe_name(), check(&g));
            }
            for kind in d.kinds() {
                let g = try_build_app_graph(&d, kind, t, 4 * IK_CHUNK, 4, &[]).unwrap();
                eprintln!("{}: {:?}", g.recipe_name(), check(&g));
            }
        }
    }

    /// The programs of step `l` and those a queue trace takes, each checked for what lies on the same bytes, and
    /// the step's scratch.
    fn same_scratch(l: &super::lower::Lowered) -> (Vec<usize>, usize, u64) {
        let need = bind::scratch(l).unwrap().1;
        let fresh = || {
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
            let area = arena.persistent(need, bind::ALIGN).unwrap();
            (arena, area)
        };
        let (mut arena, area) = fresh();
        // (persistent buffers count here by their sizes alone, and every operation gets those of two groups)
        let mut names = BTreeMap::new();
        let sizes: std::collections::BTreeMap<_, _> = l.buffers.iter().filter(|b| b.persistent).map(|b| (b.name.clone(), bind::up(b.bytes).unwrap())).collect();
        for (name, bytes) in sizes {
            if arena.remaining() < bytes {
                arena = fresh().0;
            }
            names.insert(name, arena.persistent(bytes, bind::ALIGN).unwrap());
        }
        let spans = bind::spans(l, &names, area).unwrap();
        let (ps, traced) = (program::programs(l, &spans).unwrap(), program::plain(l, &spans).unwrap());
        program::own_bytes(l, &spans, &ps).unwrap();
        program::own_bytes(l, &spans, &traced).unwrap();
        (ps.iter().map(|p| p.nodes).collect(), traced.len(), need)
    }

    /// The steps lanes share at a long context are several programs, and what one of them computes for itself
    /// lies where the others have theirs: in the programs that run and in those a queue trace takes.
    #[test]
    fn the_programs_of_a_shared_step_use_the_same_scratch() {
        use super::draft;
        let (max_ctx, lanes) = (262_144, 4);
        for fp8 in [true, false] {
            let d = draft::tests::drafting(fp8);
            let (p, nch) = (plan::Plan { max_ctx, tile: 128, lanes, ..Default::default() }, plan::chunks(&d, max_ctx));
            let mut most = [0; 2];
            for (n, t) in plan::shared_shapes(lanes, 8) {
                let l = plan::lanes_lower(&d, &p, nch, t, n).unwrap();
                let apart: u64 = l.buffers.iter().filter(|b| !b.persistent).map(|b| bind::up(b.bytes).unwrap()).sum();
                let (nodes, traced, need) = same_scratch(&l);
                eprintln!("{n} lanes of {t} rows, FP8 {fp8}: programs of {nodes:?} nodes ({traced} in a trace), scratch {need} bytes, {apart} apart");
                most = [most[0].max(need), most[1].max(apart)];
            }
            assert!(most[0] < most[1] * 9 / 10, "{most:?}");
        }
    }

    /// So do those of the steps a lane takes alone: of every width, over every length of its context, steered
    /// or not.
    #[test]
    fn the_programs_of_a_lane_s_own_step_use_the_same_scratch() {
        use super::draft;
        for (fp8, max_ctx, steer_app) in [(true, 262_144, Some(20)), (false, 1_048_576, None)] {
            let d = draft::tests::drafting(fp8);
            let p = plan::Plan { max_ctx, tile: 128, lanes: 1, steer_app, ..Default::default() };
            let most = plan::chunks(&d, max_ctx);
            let lengths: std::collections::BTreeSet<_> = (1..=most).map(|n| super::super::step_bucket(n, most)).collect();
            let steps: Vec<_> = lengths.iter().flat_map(|&nch| plan::lane_rows(&d).map(move |t| (nch, t))).collect();
            std::thread::scope(|s| {
                for part in steps.chunks(steps.len().div_ceil(8)) {
                    let (d, p) = (&d, &p);
                    s.spawn(move || {
                        for &(nch, t) in part {
                            let (nodes, traced, need) = same_scratch(&plan::lane_lower(d, p, nch, t).unwrap());
                            eprintln!("{t} rows over {nch} chunks, FP8 {fp8}: programs of {nodes:?} nodes ({traced} in a trace), scratch {need} bytes");
                        }
                    });
                }
            });
        }
    }

    /// The global attention of a tile in halves is that of two tiles of half the rows, the second at its own
    /// position, but for the keys and values, which the tile stores once; the scores of both take the same
    /// bytes, in programs of their own.
    #[test]
    fn a_tile_in_halves_attends_as_two_tiles_of_half_its_rows() {
        for fp8 in [false, true] {
            let mut d = routed(256).with_fp8_banks(fp8);
            let kind = d.kinds().into_iter().find(|k| !k.sliding).unwrap();
            let lowered = |d: &IkDims, t| plan::prompt_lower(&try_build_app_graph(d, kind, t, 64 * IK_CHUNK, 64, &[]).unwrap()).unwrap();
            let (whole, half) = (lowered(&d, 256), lowered(&d, 128));
            d.attend = 128 * 64;
            assert!(d.halved(256, 64) && !d.halved(256, 32) && !d.halved(128, 64));
            let two = lowered(&d, 256);
            // (an operation without the names and places of its operands)
            let shape = |l: &lower::Lowered, node: &str| {
                let of = |v: &lower::Operand| (l.buffers[v.buffer].name.replace("half0_", "").replace("half1_", ""), v.dims.clone(), v.bytes);
                let ops: Vec<_> = l.ops.iter().filter(|op| op.node == node).collect();
                assert_eq!(ops.len(), 1, "{node}");
                let work = match &ops[0].work {
                    lower::Work::Tpc(c) => format!("{:?} {:?}", c.kernel, c.scalars),
                    lower::Work::Matrix(m) => format!("{m:?}"),
                    lower::Work::Values(v) => format!("{v:?}"),
                    _ => panic!("{node}"),
                };
                (work, ops[0].outputs.iter().map(of).collect::<Vec<_>>(), ops[0].inputs.iter().map(|v| (v.dims.clone(), v.bytes)).collect::<Vec<_>>())
            };
            for op in ["qprep", "bias_gemm", "qk", "softmax", "pv"] {
                for part in ["half0_", "half1_"] {
                    assert_eq!(shape(&two, &format!("A_{part}{op}")), shape(&half, &format!("A_{op}")), "{part}{op}");
                }
            }
            for op in ["qx", "kx", "vx", "attn"] {
                assert_eq!(shape(&two, &format!("A_{op}_gemm")), shape(&whole, &format!("A_{op}_gemm")), "{op}");
            }
            // each half at its position
            let cursor = |part: &str| {
                let op = two.ops.iter().find(|op| op.node == format!("A_{part}softmax")).unwrap();
                two.buffers[op.inputs[2].buffer].name.clone()
            };
            assert_eq!([cursor("half0_"), cursor("half1_")], ["cursor", crate::engine::inkling2::SECOND_HALF]);
            let c = check_lowered(&two);
            let spans: Vec<_> = {
                let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
                two.buffers.iter().map(|b| arena.persistent(b.bytes, bind::ALIGN).unwrap()).collect()
            };
            let ps = program::programs(&two, &spans).unwrap();
            let at = |node: &str| {
                let i = two.ops.iter().position(|op| op.node == node).unwrap();
                ps.iter().position(|p| p.ops.contains(&i)).unwrap()
            };
            assert!(at("A_half0_pv") < at("A_half1_qk") && at("A_half0_combine") == at("A_half1_combine"));
            assert!(c.scratch < bind::scratch(&whole).unwrap().1 * 6 / 10);
            eprintln!("a tile in halves, FP8 {fp8}: {} programs, {} MiB of scratch, whole {}", ps.len(), c.scratch >> 20, bind::scratch(&whole).unwrap().1 >> 20);
        }
    }

    /// Every program of the step, the drafter, several lanes and the prompt passes the checks a session
    /// makes of it before a card sees it, bound to made-up addresses: a view that is not aligned or leaves
    /// its buffer, a read of bytes no product or kernel stored, a rewrite nothing waits for. With the
    /// kernel objects at `GAUDIUM_KERNELS` their pins are checked too; without them a text of no
    /// instructions stands in for each, under its own operands and contract.
    #[test]
    fn the_mini_step_programs_pass_the_dag_checks() {
        use crate::engine::direct_abi::{host_kernel, host_table, TableTexts, Texts};
        use g2cf_exec::{
            arena::Span,
            packets::{
                dag::{CompactOwner, Dag, Node},
                SyncPool,
            },
            tpc::{Cache, KERNEL_BYTES},
        };
        let dir = std::env::var_os("GAUDIUM_KERNELS").map(std::path::PathBuf::from);
        let read = dir.as_ref().map(|dir| TableTexts::load(&kernels::DEFS, dir).unwrap());
        let table = host_table(&kernels::DEFS, read.as_ref()).unwrap();
        let mut passes = Texts::new();
        passes.unread = dir.is_none();
        for (p, words) in pieces::programs().unwrap() {
            passes.load_pinned(p, words, dir.as_deref().unwrap_or(std::path::Path::new(""))).unwrap();
        }
        let experts: Vec<_> = passes
            .pinned
            .iter()
            .map(|&(p, words)| {
                let real = if passes.unread { None } else { Some(p.authenticate(&passes.files[p.file], words).unwrap()) };
                host_kernel(p.spec, words, real).unwrap()
            })
            .collect();
        let texts: Vec<_> = table.iter().chain(&experts).collect();
        let window = |code: Span, i: usize| code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).unwrap();
        // The texts and the command pages, apart from the data as in a session.
        let code = Arena::hbm(0x1001_60f8_0000_0000, texts.len() as u64 * KERNEL_BYTES).unwrap().backing();
        let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20).unwrap().backing();
        // The route words and the run table, in one window beside the data.
        let mut control = Arena::hbm(0x1001_60f0_0000_0000, 64 << 20).unwrap();
        let words = control.persistent(ROUTE_ARENA, 4096).unwrap();
        let owner = CompactOwner { table: control.persistent(512 << 10, 4096).unwrap(), depth: 128, caps: g2cf_proto::mme_indirect::CAP_ALL };
        // The edges of the lowering are all there are: the constructor refuses a read of bytes whose
        // writer the reader does not wait for.
        // A program without experts is one completion window, whose group is 128 deep; one with
        // experts reads its route words in the order the session issues its products.
        let completes = |nodes: &[Node], buffers: &[Span], what: &str, records: Option<u32>| {
            let staged: Vec<_> = texts.iter().enumerate().map(|(i, &k)| (window(code, i), k)).collect();
            let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
            if nodes.iter().any(|n| matches!(n.op, Operation::CompactMme(_))) {
                let dag = Dag::new_tiled_mixed_routed(nodes, buffers, commands, &staged, &pool, owner).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(dag.window_increments().iter().all(|&n| n < 128), "{what}");
                assert_eq!(dag.compact_records(), records, "{what}");
                return;
            }
            let dag = Dag::new_tiled_mixed_pipeline(nodes, buffers, commands, &staged, &pool).unwrap_or_else(|e| panic!("{what}: {e:?}"));
            assert!(dag.increments() < 128, "{what}: {} completions", dag.increments());
        };
        // Builds every launch over `buffers`.
        let host = |buffers: &[Span], op: &lower::Op, launch: program::Launch<'_>| -> Result<Operation, String> {
            let (i, t, scalars, space) = match launch {
                program::Launch::Table(call, t) => (call.kernel as usize, t, call.scalars.clone(), call.space),
                program::Launch::Expert(Step::Routed(train, _)) => return Ok(Operation::CompactMme(train)),
                program::Launch::Expert(Step::Kernel(p, t, scalars)) => {
                    let slot = passes.slot(p, pieces::published(p.file)).ok_or("a program of the pass is not listed")?;
                    (table.len() + slot, t, scalars, p.space)
                }
                program::Launch::Steer { .. } => {
                    return Err("steer launch requires steer kernel staged".into());
                }
            };
            texts[i].launch(buffers, window(code, i), &t, &scalars, space, Cache::Prefetch).map(Operation::Tpc).map_err(|e| format!("{}: {e:?}", op.node))
        };
        // Word `n` of the program's table belongs to matrix descriptor `n`, plain ones included.
        let in_place = |nodes: &[Node]| {
            let (mut before, mut table) = (0u64, None);
            for n in nodes {
                match &n.op {
                    Operation::CompactMme(t) => {
                        let first = t.routes().address() - 4 * before;
                        assert_eq!(*table.get_or_insert(first), first);
                        before += u64::from(t.slots());
                    }
                    o => before += u64::from(lower::tiles(o)),
                }
            }
        };
        // A decode step is checked in the listed order and in the one it is served in, which holds the same
        // operations behind the same ones, the routed products at their places.
        let mut moved = 0;
        let mut step_completes = |nodes: Vec<Node>, buffers: &[Span], what: &str, records: Option<u32>| {
            completes(&nodes, buffers, what, records);
            let kinds = |nodes: &[Node]| nodes.iter().map(|n| matches!(n.op, Operation::CompactMme(_))).collect::<Vec<_>>();
            let issued = StepOrder::Critical.issue(nodes.clone()).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(kinds(&issued), kinds(&nodes), "{what}");
            in_place(&issued);
            completes(&issued, buffers, &format!("{what}, critical order"), records);
            // (issuing it again moves nothing: what a Rapid candidate of the same priorities finds)
            let edges = |nodes: &[Node]| nodes.iter().map(|n| n.after.clone()).collect::<Vec<_>>();
            let again = StepOrder::Critical.issue(issued.clone()).unwrap();
            assert_eq!(edges(&again), edges(&issued), "{what}");
            moved += usize::from(edges(&issued) != edges(&nodes));
        };
        for (max_ctx, fp8) in [(1, false), (4, false), (16, false), (256, false), (4, true)].map(|(n, fp8)| (n * IK_CHUNK, fp8)) {
            let d = routed(1).with_fp8_banks(fp8);
            let nch = plan::chunks(&d, max_ctx);
            let l = plan::lane_lower(&d, &plan::Plan { max_ctx, ..Default::default() }, nch, 1).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
            let mut persistent = BTreeMap::new();
            for b in l.buffers.iter().filter(|b| b.persistent) {
                persistent.insert(b.name.clone(), arena.persistent(b.bytes, bind::ALIGN).unwrap());
            }
            let area = arena.persistent(bind::scratch(&l).unwrap().1, bind::ALIGN).unwrap();
            let buffers = [arena.backing(), words];
            let spans = bind::spans(&l, &persistent, area).unwrap();
            let edges = bind::edges(&l, &spans).unwrap();
            let mut routes = Routes::new(words);
            let ps = program::programs(&l, &spans).unwrap();
            for p in &ps {
                let (_, at) = program::place(&l, &spans, p, &mut routes).unwrap();
                let nodes = program::nodes(&l, &spans, &edges, p, at, &mut |op, launch| host(&[buffers[0], words, code], op, launch)).unwrap();
                assert_eq!(nodes.len(), p.nodes);
                in_place(&nodes);
                step_completes(nodes, &buffers, "step", program::records(&l, &spans, p).unwrap());
            }
            eprintln!(
                "step nch={nch}: {} programs, nodes {:?}, {} bytes of route words",
                ps.len(),
                ps.iter().map(|p| p.nodes).collect::<Vec<_>>(),
                routes.taken()
            );
        }
        // The drafter's programs and the step that checks a block, bound as the runtime binds them.
        for (max_ctx, window) in [(4 * IK_CHUNK, 1024), (4 * IK_CHUNK, 4096), (256 * IK_CHUNK, 1024)] {
            use super::draft;
            let d = draft::tests::windowed(false, window);
            let g = draft::geom(&d, max_ctx, plan::MAX_TILE).unwrap().unwrap();
            let p = plan::build(&d, max_ctx, plan::MAX_TILE).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 120 << 30).unwrap();
            let bufs: BTreeMap<String, _> = p.buffers.iter().map(|(n, &b)| (n.clone(), arena.persistent(b, bind::ALIGN).unwrap())).collect();
            let rows = runtime::Rows::carve(&d, p.tile, &mut |b| arena.persistent(b, bind::ALIGN).map_err(|e| e.to_string())).unwrap();
            let scratch = arena.persistent(p.scratch, bind::ALIGN).unwrap();
            let buffers = [arena.backing(), words];
            let mut routes = Routes::new(words);
            let nch = plan::chunks(&d, max_ctx);
            let mut runs = vec![];
            for l in [draft::block(&g, nch, g.c.block, 1).unwrap(), draft::context(&g, 8).unwrap(), draft::context(&g, 1).unwrap()] {
                let names = draft::step_names(&g, &d, &l, &bufs, 0).unwrap();
                runs.push((l, names));
            }
            for rows in draft::COUNTS.map(|n| n + 1) {
                runs.push((plan::lane_lower(&d, &p, nch, rows).unwrap(), bufs.clone()));
            }
            let steps = runs.len();
            let key = PromptKey::Context(p.tile);
            let (l, _) = runtime::prompt_graph(&d, Some(&g), max_ctx, key).unwrap();
            let names = runtime::prompt_names(&rows, &bufs, &d, Some(&g), None, key, &l).unwrap();
            runs.push((l, names));
            for window in draft::windows(g.vocab_pad) {
                runs.push((draft::fold(&g, window.end - window.start).unwrap(), bufs.clone()));
            }
            for (i, (l, names)) in runs.iter().enumerate() {
                let spans = bind::spans(l, names, scratch).unwrap();
                let edges = bind::edges(l, &spans).unwrap();
                let ps = program::programs(l, &spans).unwrap();
                program::own_bytes(l, &spans, &ps).unwrap();
                eprintln!("drafter graph {i} at {max_ctx}: programs of {:?} nodes", ps.iter().map(|p| p.nodes).collect::<Vec<_>>());
                for prog in ps {
                    let (_, at) = program::place(l, &spans, &prog, &mut routes).unwrap();
                    let nodes = program::nodes(l, &spans, &edges, &prog, at, &mut |op, launch| host(&[buffers[0], words, code], op, launch)).unwrap();
                    in_place(&nodes);
                    let (what, records) = (format!("drafter graph {i}"), program::records(l, &spans, &prog).unwrap());
                    // (the last ones are the prompt's context and the load's folds)
                    if i < steps { step_completes(nodes, &buffers, &what, records) } else { completes(&nodes, &buffers, &what, records) }
                }
            }
        }
        // The steps several lanes share, with a context behind the last lane's rows.
        for fp8 in [true, false] {
            use super::draft;
            let max_ctx = 4 * IK_CHUNK;
            let d = draft::tests::drafting(fp8);
            let g = draft::geom(&d, max_ctx, plan::MAX_TILE).unwrap().unwrap();
            let p = plan::build_lanes(&d, max_ctx, plan::MAX_TILE, 4, Default::default()).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 120 << 30).unwrap();
            let bufs: BTreeMap<String, _> = plan::placed(&d, &p.buffers).into_iter().map(|(n, b)| (n.to_string(), arena.persistent(b, bind::ALIGN).unwrap())).collect();
            let scratch = arena.persistent(p.scratch, bind::ALIGN).unwrap();
            let buffers = [arena.backing(), words];
            for (n, t) in plan::shared_shapes(4, 8) {
                let mut routes = Routes::new(words);
                let taps = draft::context(&g, t).unwrap();
                let names = draft::step_names(&g, &d, &taps, &bufs, (n as u64 - 1) * t).unwrap();
                let block = (t > 1).then(|| (draft::block(&g, 1, t, n).unwrap(), bufs.clone()));
                for (l, names) in [(plan::lanes_lower(&d, &p, 1, t, n).unwrap(), bufs.clone()), (taps, names)].into_iter().chain(block) {
                    let spans = bind::spans(&l, &names, scratch).unwrap();
                    let edges = bind::edges(&l, &spans).unwrap();
                    let ps = program::programs(&l, &spans).unwrap();
                    program::own_bytes(&l, &spans, &ps).unwrap();
                    eprintln!("{n} lanes of {t} rows: programs of {:?} nodes", ps.iter().map(|p| p.nodes).collect::<Vec<_>>());
                    for prog in ps {
                        let (_, at) = program::place(&l, &spans, &prog, &mut routes).unwrap();
                        let nodes = program::nodes(&l, &spans, &edges, &prog, at, &mut |op, launch| host(&[buffers[0], words, code], op, launch)).unwrap();
                        in_place(&nodes);
                        step_completes(nodes, &buffers, &format!("{n} lanes of {t} rows"), program::records(&l, &spans, &prog).unwrap());
                    }
                }
            }
        }
        assert!(moved > 0);
        // Every prompt graph use, bound as the runtime binds it: the plan's named buffers and the
        // tile's rows.
        for (max_ctx, fp8) in [(4 * IK_CHUNK, false), (256 * IK_CHUNK, false), (4 * IK_CHUNK, true)] {
            let d = routed(plan::MAX_TILE).with_fp8_banks(fp8);
            let widest = plan::chunks(&d, max_ctx);
            let p = plan::fit(&d, max_ctx, u64::MAX).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 120 << 30).unwrap();
            let bufs: BTreeMap<String, _> =
                p.buffers.iter().map(|(n, &b)| (n.clone(), arena.persistent(b, bind::ALIGN).unwrap())).collect();
            let rows = runtime::Rows::carve(&d, p.tile, &mut |b| arena.persistent(b, bind::ALIGN).map_err(|e| e.to_string()))
                .unwrap();
            let scratch = arena.persistent(p.scratch, bind::ALIGN).unwrap();
            let mut routes = Routes::new(words);
            let buffers = [arena.backing(), words];
            let mut keys = vec![PromptKey::Embed(plan::MAX_TILE), PromptKey::Embed(8), PromptKey::Final(plan::MAX_TILE), PromptKey::Head(255)];
            for a in 0..d.n_apps {
                for (t, nch) in [(p.tile, 1), (8, widest)] {
                    keys.push(PromptKey::App(a, t, if d.apps[a].sliding { 0 } else { nch }));
                }
            }
            // The widest attention of a full tile: one global application stands for all.
            let global = d.apps.iter().position(|a| !a.sliding).unwrap();
            for t in [p.tile, p.tile / 2, p.tile / 4] {
                keys.push(PromptKey::App(global, t, plan::tile_chunks(&d, t, max_ctx)));
            }
            let (mut most, mut placed) = (0, [0; 2]);
            for key in keys {
                // (as it is, and a global attention in halves)
                let halved = match key {
                    PromptKey::App(_, t, nch) if t > 8 && nch > 1 => Some(IkDims { attend: t * nch / 2, ..d.clone() }),
                    _ => None,
                };
                for d in [Some(d.clone()), halved].into_iter().flatten() {
                    let (l, what) = runtime::prompt_graph(&d, None, max_ctx, key).unwrap();
                    let names = runtime::prompt_names(&rows, &bufs, &d, None, None, key, &l).unwrap();
                    let spans = bind::spans(&l, &names, scratch).unwrap();
                    // every launch of a half reads the position the host writes for it
                    for op in &l.ops {
                        let half = [0, 1].into_iter().find(|j| op.node.contains(&format!("half{j}_")));
                        let slot = if op.node.ends_with("qprep") { 4 } else { 2 };
                        if let (Some(j), true) = (half, ["qprep", "softmax"].iter().any(|n| op.node.ends_with(n))) {
                            let at = bind::view(&spans, &op.inputs[slot]).unwrap();
                            assert_eq!((at.address(), at.bytes()), (rows.cursor.address() + j * bind::ALIGN, 4), "{what}: {}", op.node);
                            placed[j as usize] += 1;
                        }
                    }
                    let edges = bind::edges(&l, &spans).unwrap();
                    let programs = program::programs(&l, &spans).unwrap();
                    program::own_bytes(&l, &spans, &programs).unwrap();
                    program::own_bytes(&l, &spans, &program::plain(&l, &spans).unwrap()).unwrap();
                    for prog in programs {
                        let (_, at) = program::place(&l, &spans, &prog, &mut routes).unwrap();
                        let nodes = program::nodes(&l, &spans, &edges, &prog, at, &mut |op, launch| host(&[buffers[0], words, code], op, launch)).unwrap();
                        in_place(&nodes);
                        most = most.max(nodes.len());
                        completes(&nodes, &buffers, &what, program::records(&l, &spans, &prog).unwrap());
                    }
                }
            }
            assert!(placed[0] > 0 && placed[0] == placed[1], "{placed:?}");
            eprintln!(
                "prompt graphs at {max_ctx}, {}-row tiles: at most {most} nodes in a program, {} bytes of route words",
                p.tile,
                routes.taken()
            );
        }
        // A tile that attends page by page: its parts have every operation of the application, the groups every
        // row of every page once, and the merge of some pages is that of a tile that reads no others.
        // One page more than the programs of a load may take: no tile of it goes by pages, and the chunks it reads
        // are bound by its scores as they always were.
        for pages in [64, 65, 256] {
            let whole = routed(plan::MAX_TILE);
            let p = plan::fit(&IkDims { paged: u64::MAX, ..whole.clone() }, pages * IK_CHUNK, u64::MAX).unwrap();
            assert_eq!(p.paged, if pages == 64 { plan::MAX_TILE } else { 0 });
            let d = IkDims { paged: p.paged, ..whole.clone() };
            if p.paged == 0 {
                assert!((1..=pages).all(|nch| !d.pages(p.tile, nch)));
                assert_eq!(plan::tile_chunks(&d, p.tile, pages * IK_CHUNK), (i32::MAX as u64 / (d.nh * p.tile * d.chunk)).min(pages));
            }
        }
        for max_ctx in [64 * IK_CHUNK, 10 * IK_CHUNK] {
            use super::pages::{Paged, Part, Piece};
            let whole = routed(plan::MAX_TILE);
            let p = plan::fit(&IkDims { paged: u64::MAX, ..whole.clone() }, max_ctx, u64::MAX).unwrap();
            assert_eq!(p.paged, plan::MAX_TILE);
            let d = IkDims { paged: p.paged, ..whole.clone() };
            let (t, all) = (p.tile, plan::chunks(&d, max_ctx));
            assert_eq!((plan::tile_chunks(&d, t, max_ctx), plan::next_tile(&d, t, max_ctx, max_ctx - t, u64::MAX, &|_| all).1), (all, t));
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 120 << 30).unwrap();
            let bufs: BTreeMap<String, _> = p.buffers.iter().map(|(n, &b)| (n.clone(), arena.persistent(b, bind::ALIGN).unwrap())).collect();
            let rows = runtime::Rows::carve(&d, t, &mut |b| arena.persistent(b, bind::ALIGN).map_err(|e| e.to_string())).unwrap();
            let scratch = arena.persistent(p.scratch, bind::ALIGN).unwrap();
            let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().persistent(Paged::sram(), bind::ALIGN).unwrap();
            let mut routes = Routes::new(words);
            let buffers = [arena.backing(), words, sram, code];
            let global = d.apps.iter().position(|a| !a.sliding).unwrap();
            for nch in [8, all] {
                let (mut had, mut stats, mut places) = (vec![], vec![], None);
                for part in Part::all(nch) {
                    let key = PromptKey::Part(global, t, part);
                    let (l, what) = runtime::prompt_graph(&d, None, max_ctx, key).unwrap();
                    let names = runtime::prompt_names(&rows, &bufs, &d, None, None, key, &l).unwrap();
                    let spans = bind::spans(&l, &names, scratch).unwrap();
                    assert_eq!(*places.get_or_insert(spans.clone()), spans, "{what}: every part finds the same places");
                    let edges = bind::edges(&l, &spans).unwrap();
                    let programs = program::programs(&l, &spans).unwrap();
                    program::own_bytes(&l, &spans, &programs).unwrap();
                    let of = part.ops(&l).unwrap();
                    for prog in programs.iter().filter(|p| of.contains(&p.ops.start)) {
                        assert!(prog.ops.end <= of.end, "{what}");
                        had.extend(prog.ops.clone());
                        if let (Part::Pages(first), lower::Work::Pages(w)) = (part, &l.ops[prog.ops.start].work) {
                            let (pieces, order) = w.group(&l.ops[prog.ops.start], &spans, first, sram).unwrap();
                            let mut node = |piece| match piece {
                                Piece::Scores(o) | Piece::Values(o) => o,
                                Piece::Softmax(call, t) => {
                                    stats.push((t[4].buffer.address(), t[4].buffer.bytes()));
                                    (kernels::DEFS[call.kernel as usize].validate)(&t, &call.scalars, &call.space).unwrap();
                                    host(&buffers, &l.ops[prog.ops.start], program::Launch::Table(&call, t)).unwrap()
                                }
                            };
                            let mut nodes: Vec<Node> = pieces.into_iter().map(|p| Node { op: node(p), after: vec![] }).collect();
                            order.into_iter().for_each(|(from, to)| nodes[to].after.push(from));
                            let nodes = Dag::with_tiled_reuse(nodes, &buffers, &[sram]).unwrap_or_else(|e| panic!("{what}: {e}"));
                            assert!(Dag::tiled_window_pages(&nodes, &[sram], 128).unwrap() > 0);
                            continue;
                        }
                        let (_, at) = program::place(&l, &spans, prog, &mut routes).unwrap();
                        let nodes = program::nodes(&l, &spans, &edges, prog, at, &mut |op, launch| host(&[buffers[0], words, code], op, launch)).unwrap();
                        in_place(&nodes);
                        completes(&nodes, &[arena.backing(), words], &what, program::records(&l, &spans, prog).unwrap());
                    }
                    if matches!(part, Part::Merge(n) if n < 16) {
                        let one = runtime::prompt_graph(&whole, None, max_ctx, PromptKey::App(global, t, nch)).unwrap().0;
                        let merge = |l: &lower::Lowered| l.ops.iter().find(|o| o.node.ends_with("combine")).map(|o| (o.work.clone(), o.inputs.iter().map(|v| (v.dims.clone(), v.offset, v.bytes)).collect::<Vec<_>>())).unwrap();
                        assert_eq!(merge(&l), merge(&one));
                    }
                }
                had.dedup();
                assert!(had.iter().copied().eq(0..had.len()), "{had:?}");
                stats.sort_unstable();
                assert!(stats.windows(2).all(|w| w[0].0 + w[0].1 == w[1].0), "a row of a page is missing or comes twice");
                let pages = nch.next_multiple_of(super::pages::GROUP).min(all);
                assert_eq!(stats.iter().map(|s| s.1).sum::<u64>(), pages * d.nh * t * 2 * 64 * 4);
            }
        }
    }

    /// Steering OFF produces identical plans and lowered graphs; steering ON injects one valid
    /// `gaudium_steer` node at the target application (including looped applications >= n_layers
    /// and drafter taps), leaves `steer_in` persistent and unoverwritten, and accounts for every
    /// byte in `Plan::mem_report`.
    #[test]
    fn steered_step_lanes_and_prompt_graphs_pass_checks_and_off_is_identical() {
        use super::draft;
        use super::prompt::Slot;
        let max_ctx = 4 * IK_CHUNK;
        let d = draft::tests::drafting(true);
        let g_draft = draft::geom(&d, max_ctx, plan::MAX_TILE).unwrap().unwrap();
        let keep = crate::engine::direct_lanes::LaneKeep { slots: 2, shelves: 1, rows: 2 * IK_CHUNK };

        // 1) Steering OFF is bit-for-bit identical in plan, buffers, memory report, and lowered ops.
        let p_off = plan::build_lanes(&d, max_ctx, plan::MAX_TILE, 4, keep).unwrap();
        let p_none = plan::build_lanes_steered(&d, max_ctx, plan::MAX_TILE, 4, keep, None).unwrap();
        assert_eq!(p_off, p_none);
        assert_eq!(p_off.steer_app, None);
        assert_eq!(p_off.step_residual_name(30), "A30_out");
        assert_eq!(p_off.prompt_residual_slot(30), Slot::Src(31));

        let step_g = try_build_step_graph(&d, max_ctx, 4, 1, &[]).unwrap();
        let l_off = plan::step_lower(&step_g).unwrap();
        let l_none = plan::step_lower_steered(&step_g, None, d.hid).unwrap();
        assert_eq!(l_off.buffers, l_none.buffers);
        assert_eq!(l_off.ops, l_none.ops);
        assert_eq!(l_off.control, l_none.control);

        // 2) Steering ON across trunk positions: first (0), drafter tap (5), looped > n_layers (30), last (47).
        for sl in [0usize, 5, 30, d.n_apps - 1] {
            let p = plan::build_lanes_steered(&d, max_ctx, plan::MAX_TILE, 4, keep, Some(sl)).unwrap();
            assert_eq!(p.steer_app, Some(sl));
            assert_eq!(p.step_residual_name(sl), plan::STEER_IN);
            assert_eq!(p.step_residual_name((sl + 1) % d.n_apps), format!("A{}_out", (sl + 1) % d.n_apps));
            assert_eq!(p.prompt_residual_slot(sl), Slot::Named(plan::STEER_IN.to_string()));
            assert_eq!(p.prompt_residual_slot((sl + 1) % d.n_apps), Slot::Src((sl + 1) % d.n_apps + 1));
            assert!(p.buffers.contains_key(plan::STEER_DIR));
            assert!(p.buffers.contains_key(plan::STEER_DOSE));
            assert!(p.buffers.contains_key(plan::STEER_IN));
            assert!(p.buffers.contains_key(&format!("A{sl}_out")));
            let (report, total) = p.mem_report(&d, &Default::default()).unwrap();
            assert!(report.matches_plan(total) && total == p.serving_bytes().unwrap());
            assert!(p.code > p_off.code);

            // 1L K=0 and 1L drafted check (8 rows)
            for rows in [1u64, 8] {
                let l = plan::lane_lower(&d, &p, 4, rows).unwrap();
                let c = check_lowered(&l);
                assert!(c.ops > l_off.ops.len() || rows > 1);
                let steer_pos = l.ops.iter().position(|o| o.node == format!("A{sl}_steer")).unwrap();
                assert_eq!(l.ops[steer_pos].work, lower::Work::Steer { rows: rows as u32, slots: 1 });
                // steer_in is written once (by steer_pos - 1) and never overwritten later.
                let in_idx = l.buffers.iter().position(|b| b.name == plan::STEER_IN).unwrap();
                let writers: Vec<usize> = l.ops.iter().enumerate()
                    .filter(|(_, o)| o.outputs.iter().any(|v| v.buffer == in_idx))
                    .map(|(i, _)| i)
                    .collect();
                assert_eq!(writers, vec![steer_pos - 1]);
            }

            // 4L shared step (4 lanes x 2 rows)
            let ll = plan::lanes_lower(&d, &p, 4, 2, 4).unwrap();
            check_lowered(&ll);
            let steer_op = ll.ops.iter().find(|o| o.node == format!("A{sl}_steer")).unwrap();
            assert_eq!(steer_op.work, lower::Work::Steer { rows: 8, slots: 4 });

            // Prompt tile App(sl) -> steer_in, then Steer(t) -> Slot::Src(sl + 1)
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 120 << 30).unwrap();
            let bufs: BTreeMap<String, _> = p.buffers.iter().map(|(n, &b)| (n.clone(), arena.persistent(bind::up(b).unwrap(), bind::ALIGN).unwrap())).collect();
            let row_bufs = runtime::Rows::carve(&d, p.tile, &mut |b| arena.persistent(bind::up(b).unwrap(), bind::ALIGN).map_err(|e| e.to_string())).unwrap();
            let nkey = if d.apps[sl].sliding { 0 } else { 4 };
            let app_key = PromptKey::App(sl, p.tile, nkey);
            let (al, _) = runtime::prompt_graph(&d, Some(&g_draft), max_ctx, app_key).unwrap();
            let anames = runtime::prompt_names(&row_bufs, &bufs, &d, Some(&g_draft), Some(sl), app_key, &al).unwrap();
            assert_eq!(anames["A_out"], bufs[plan::STEER_IN]);

            let steer_key = PromptKey::Steer(p.tile);
            let (sl_graph, _) = runtime::prompt_graph(&d, Some(&g_draft), max_ctx, steer_key).unwrap();
            check_lowered(&sl_graph);
            let snames = runtime::prompt_names(&row_bufs, &bufs, &d, Some(&g_draft), Some(sl), steer_key, &sl_graph).unwrap();
            assert_eq!(snames[plan::STEER_IN], bufs[plan::STEER_IN]);
            assert_eq!(snames[plan::STEER_DIR], bufs[plan::STEER_DIR]);
            assert_eq!(snames[plan::STEER_DOSE], bufs[plan::STEER_DOSE]);
            assert_ne!(snames[lower::STEER_OUT], bufs[plan::STEER_IN]);
        }

        // Out-of-range application index is refused before opening the card.
        assert!(plan::build_lanes_steered(&d, max_ctx, plan::MAX_TILE, 1, Default::default(), Some(d.n_apps)).is_err());
    }

    #[test]
    fn inkling2_steer_units_cover_all_looped_applications() {
        use crate::engine::direct_steer::{model_steer_units, resolve_patch};
        use crate::steer::Source as SteerSource;
        let spec = mini();
        assert_eq!(spec.n_layers, 24);
        assert_eq!(model_steer_units(&spec), 48);

        let write_patch = |tag: &str, layer: u64| {
            let path = std::env::temp_dir().join(format!("gaudium_ik2_steer_{tag}_{}.json", std::process::id()));
            let json = crate::steer::tests::file(spec.hidden as usize, &[layer], "");
            std::fs::write(&path, json).unwrap();
            SteerSource::new(&path, None)
        };

        // Looped application 30 (>= n_layers=24, < n_apps=48) is accepted.
        let ok_src = write_patch("app30", 30);
        let plan = resolve_patch(Some(&ok_src), &spec).unwrap().unwrap();
        assert_eq!(plan.layer, 30);
        assert_eq!(plan.hidden, spec.hidden);
        let _ = std::fs::remove_file(&ok_src.path);

        // Application 48 (== n_apps) is refused.
        let bad_src = write_patch("app48", 48);
        assert!(resolve_patch(Some(&bad_src), &spec).is_err());
        let _ = std::fs::remove_file(&bad_src.path);
    }
}


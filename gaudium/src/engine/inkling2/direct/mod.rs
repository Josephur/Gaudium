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
pub(crate) mod lower;
pub(crate) mod plan;
pub(crate) mod program;
pub(crate) mod prompt;
pub(crate) mod reuse;
pub(crate) mod runtime;
mod taps;
pub mod worker;

#[cfg(test)]
mod tests {
    use super::runtime::{self, PromptKey};
    use super::{bind, kernels, lower, plan, program};
    use crate::engine::direct_experts::{pieces, routes::{Routes, ROUTE_ARENA}, Step};
    use crate::engine::inkling2::{
        build_embed_graph, build_final_graph, build_head_graph, packer::IkExpertFmt, tests::mini,
        try_build_app_graph, try_build_step_graph, IkDims, IK_CHUNK,
    };
    use crate::synapse::graph::GraphBuilder;
    use g2cf_exec::{arena::Arena, packets::dag::Operation, tpc::Operand};
    use std::collections::BTreeMap;

    fn routed(rows: u64) -> IkDims {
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
                lower::Work::Matrix(m) => {
                    let v = |o: &lower::Operand| bind::view(&spans, o).unwrap();
                    let ops = lower::products(*m, v(&op.inputs[0]), v(&op.inputs[1]), v(&op.outputs[0]))
                        .unwrap_or_else(|e| panic!("{}: {e}", op.node));
                    c.mme += ops.len();
                    for o in ops {
                        let tiles = lower::tiles(&o);
                        assert!(tiles > 0 && tiles <= lower::MAX_TILES, "{}: {tiles} tiles", op.node);
                        c.tiles += u64::from(tiles);
                    }
                }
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
            // Every tensor of the step is named: the step keeps them between calls.
            assert_eq!(c.scratch, 0);
        }
    }

    /// Global attention launches two products per K/V group and chunk. Every context up to the
    /// model's 1,048,576 positions lowers, the chunk doubling where the products would pass the
    /// dispatch budget.
    #[test]
    fn every_context_lowers_with_its_products_within_the_dispatch_budget() {
        let mut last = 0;
        for max_ctx in [1, 16, 64, 128, 129, 200, 256].map(|n| n * IK_CHUNK) {
            let mut d = routed(1);
            d.chunk = plan::chunk_rows(&d, max_ctx);
            assert_eq!(d.chunk, if max_ctx <= 128 * IK_CHUNK { IK_CHUNK } else { 2 * IK_CHUNK });
            let nch = plan::chunks(&d, max_ctx);
            assert!(nch * d.chunk >= max_ctx && 2 * d.nkv * nch <= plan::APP_LAUNCHES);
            let l = plan::step_lower(&try_build_step_graph(&d, max_ctx, nch, 1, &[]).unwrap()).unwrap();
            let most = *program::launches_per_application(&l).unwrap().values().max().unwrap();
            eprintln!("{max_ctx} positions in chunks of {}: at most {most} launches in one application", d.chunk);
            assert!(most > last || d.chunk > IK_CHUNK);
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
            let d = draft::tests::drafting(max_ctx, false);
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

    /// With the kernel objects at `GAUDIUM_KERNELS` (a host check, no device): every program of
    /// the step passes the DAG constructor's own edge inference and rewrite checks, kernel
    /// launches bound as the session binds them.
    #[test]
    fn the_mini_step_programs_pass_the_dag_checks() {
        use crate::engine::direct_abi::TableTexts;
        use g2cf_exec::{
            arena::Span,
            packets::{
                dag::{CompactOwner, Dag, Node},
                SyncPool,
            },
            tpc::{Cache, KernelSpec, KERNEL_BYTES},
        };
        let Some(dir) = std::env::var_os("GAUDIUM_KERNELS") else {
            eprintln!("skipped: set GAUDIUM_KERNELS to a directory of built kernel objects");
            return;
        };
        let dir = std::path::Path::new(&dir);
        let read = TableTexts::load(&kernels::DEFS, dir).unwrap();
        let auth = read.authenticated().unwrap();
        let passes = pieces::texts(dir).unwrap();
        // A text that reads the H6 tables binds only in a session that installed them: off the
        // card the summing text stands in for it with the same operands (the checks here see
        // only the tensors).
        let sum = &kernels::DEFS[kernels::K::Sum as usize];
        let sum_text = std::fs::read(dir.join(sum.file)).unwrap();
        let stand_in = |spec: KernelSpec<'static>| {
            KernelSpec { text_sha384: sum.pin, ..spec }.authenticate(g2cf_exec::kernel::Kernel::elf(&sum_text, ".text").unwrap()).unwrap()
        };
        let table: Vec<_> = kernels::DEFS
            .iter()
            .zip(auth)
            .map(|(def, a)| {
                let spec = KernelSpec { text_sha384: def.pin, operands: def.operands, scalar_words: def.scalars, validate: def.validate };
                if a.needs_h6() { stand_in(spec) } else { a }
            })
            .collect();
        let experts: Vec<_> = passes
            .pinned
            .iter()
            .map(|&(p, words)| {
                let a = p.authenticate(&passes.files[p.file], words).unwrap();
                if a.needs_h6() { stand_in(p.spec) } else { a }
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
        let completes = |nodes: &[Node], buffers: &[Span], what: &str| {
            let staged: Vec<_> = texts.iter().enumerate().map(|(i, &k)| (window(code, i), k)).collect();
            let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).unwrap();
            if nodes.iter().any(|n| matches!(n.op, Operation::CompactMme(_))) {
                let dag = Dag::new_tiled_mixed_routed(nodes, buffers, commands, &staged, &pool, owner).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(dag.window_increments().iter().all(|&n| n < 128), "{what}");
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
        for (max_ctx, fp8) in [(1, false), (4, false), (16, false), (256, false), (4, true)].map(|(n, fp8)| (n * IK_CHUNK, fp8)) {
            let mut d = routed(1).with_fp8_banks(fp8);
            d.chunk = plan::chunk_rows(&d, max_ctx);
            let nch = plan::chunks(&d, max_ctx);
            let g = try_build_step_graph(&d, max_ctx, nch, 1, &[]).unwrap();
            let l = plan::step_lower(&g).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
            let mut persistent = BTreeMap::new();
            for b in l.buffers.iter().filter(|b| b.persistent) {
                persistent.insert(b.name.clone(), arena.persistent(b.bytes, bind::ALIGN).unwrap());
            }
            let area = arena.persistent(bind::ALIGN, bind::ALIGN).unwrap();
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
                completes(&nodes, &buffers, "step");
            }
            eprintln!(
                "step nch={nch}: {} programs, nodes {:?}, {} bytes of route words",
                ps.len(),
                ps.iter().map(|p| p.nodes).collect::<Vec<_>>(),
                routes.taken()
            );
        }
        // The drafter's programs and the step that checks a block, bound as the runtime binds them.
        for max_ctx in [4 * IK_CHUNK, 256 * IK_CHUNK] {
            use super::draft;
            let d = draft::tests::drafting(max_ctx, false);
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
                runs.push((plan::step_lower(&try_build_step_graph(&d, max_ctx, nch, rows, &[]).unwrap()).unwrap(), bufs.clone()));
            }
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
                eprintln!("drafter graph {i} at {max_ctx}: programs of {:?} nodes", ps.iter().map(|p| p.nodes).collect::<Vec<_>>());
                for prog in ps {
                    let (_, at) = program::place(l, &spans, &prog, &mut routes).unwrap();
                    let nodes = program::nodes(l, &spans, &edges, &prog, at, &mut |op, launch| host(&[buffers[0], words, code], op, launch)).unwrap();
                    in_place(&nodes);
                    completes(&nodes, &buffers, &format!("drafter graph {i}"));
                }
            }
        }
        // The steps several lanes share, with a context behind the last lane's rows.
        for fp8 in [true, false] {
            use super::draft;
            let max_ctx = 4 * IK_CHUNK;
            let d = draft::tests::drafting(max_ctx, fp8);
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
                    eprintln!("{n} lanes of {t} rows: programs of {:?} nodes", ps.iter().map(|p| p.nodes).collect::<Vec<_>>());
                    for prog in ps {
                        let (_, at) = program::place(&l, &spans, &prog, &mut routes).unwrap();
                        let nodes = program::nodes(&l, &spans, &edges, &prog, at, &mut |op, launch| host(&[buffers[0], words, code], op, launch)).unwrap();
                        in_place(&nodes);
                        completes(&nodes, &buffers, &format!("{n} lanes of {t} rows"));
                    }
                }
            }
        }
        // Every prompt graph use, bound as the runtime binds it: the plan's named buffers and the
        // tile's rows.
        for (max_ctx, fp8) in [(4 * IK_CHUNK, false), (256 * IK_CHUNK, false), (4 * IK_CHUNK, true)] {
            let mut d = routed(plan::MAX_TILE).with_fp8_banks(fp8);
            d.chunk = plan::chunk_rows(&d, max_ctx);
            let widest = plan::chunks(&d, max_ctx);
            let p = plan::fit(&d, max_ctx, u64::MAX).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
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
            let mut most = 0;
            for key in keys {
                let (l, what) = runtime::prompt_graph(&d, None, max_ctx, key).unwrap();
                let names = runtime::prompt_names(&rows, &bufs, &d, None, None, key, &l).unwrap();
                let spans = bind::spans(&l, &names, scratch).unwrap();
                let edges = bind::edges(&l, &spans).unwrap();
                for prog in program::programs(&l, &spans).unwrap() {
                    let (_, at) = program::place(&l, &spans, &prog, &mut routes).unwrap();
                    let nodes = program::nodes(&l, &spans, &edges, &prog, at, &mut |op, launch| host(&[buffers[0], words, code], op, launch)).unwrap();
                    in_place(&nodes);
                    most = most.max(nodes.len());
                    completes(&nodes, &buffers, &what);
                }
            }
            eprintln!(
                "prompt graphs at {max_ctx}, {}-row tiles: at most {most} nodes in a program, {} bytes of route words",
                p.tile,
                routes.taken()
            );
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
        let d = draft::tests::drafting(max_ctx, true);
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
                let g = try_build_step_graph(&d, max_ctx, 4, rows, &[]).unwrap();
                let l = plan::step_lower_steered(&g, Some(sl), d.hid).unwrap();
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


//! Direct-SCAL engine for the Inkling 2 decoders (#425).
//!
//! Direct runs the graphs the graph-compiler path builds from the one model description in
//! `inkling2.rs`: [`lower`] maps every node to a pinned TPC text or an MME product, [`bind`] gives
//! every buffer its device address and derives the DAG edges from the bytes each operation reads
//! and writes. Nothing here depends on a model name; widths, head counts and expert formats come
//! from the checkpoint's description.

pub(crate) mod bind;
pub mod cli;
pub(crate) mod fuse;
pub(crate) mod kernels;
pub(crate) mod lower;
pub(crate) mod plan;
pub(crate) mod program;
pub(crate) mod prompt;
pub(crate) mod runtime;
pub(crate) mod share;
pub mod worker;

#[cfg(test)]
mod tests {
    use super::runtime::{self, PromptKey};
    use super::{bind, kernels, lower, plan, program, share};
    use crate::engine::inkling2::{
        build_embed_graph, build_final_graph, build_head_graph, packer::IkExpertFmt, tests::mini,
        try_build_app_graph, try_build_step_graph, IkDims, IK_CHUNK, IK_MAX_PREFILL_TILE,
    };
    use crate::synapse::graph::GraphBuilder;
    use g2cf_exec::{arena::Arena, packets::dag::Operation, tpc::Operand};
    use std::collections::BTreeMap;

    fn routed(rows: u64) -> IkDims {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        IkDims::from_spec(&mini(), rows).unwrap().with_routed(true, fmts)
    }

    #[derive(Default, Debug)]
    struct Count {
        ops: usize,
        tpc: usize,
        mme: usize,
        tiles: u64,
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

    fn check_lowered(l: &lower::Lowered) -> Count {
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
            }
        }
        let edges = bind::edges(l, &spans).unwrap();
        c.edges = edges.iter().map(Vec::len).sum();
        c.widest_wait = edges.iter().map(Vec::len).max().unwrap_or(0);
        c
    }

    #[test]
    fn the_mini_decode_step_lowers_whole() {
        let d = routed(1);
        for nch in [1, 4] {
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

    #[test]
    fn the_mini_prompt_graphs_lower_whole() {
        let t = IK_MAX_PREFILL_TILE;
        let d = routed(t);
        for g in [build_embed_graph(&d, t, &[]), build_final_graph(&d, t, &[]), build_head_graph(&d, &[])] {
            eprintln!("{}: {:?}", g.recipe_name(), check(&g));
        }
        for kind in d.kinds() {
            let g = try_build_app_graph(&d, kind, t, 4 * IK_CHUNK, 4, &[]).unwrap();
            eprintln!("{}: {:?}", g.recipe_name(), check(&g));
        }
    }

    /// With the kernel objects at `GAUDIUM_KERNELS` (a host check, no device): every program of
    /// the step passes the DAG constructor's own edge inference and rewrite checks, kernel
    /// launches bound as the session binds them.
    #[test]
    fn the_mini_step_programs_pass_the_dag_checks() {
        use crate::engine::{direct_abi::TableTexts, direct_list};
        use g2cf_exec::{
            packets::dag::Dag,
            tpc::{Cache, KERNEL_BYTES},
        };
        let Some(dir) = std::env::var_os("GAUDIUM_KERNELS") else {
            eprintln!("skipped: set GAUDIUM_KERNELS to a directory of built kernel objects");
            return;
        };
        let texts = TableTexts::load(&kernels::DEFS, std::path::Path::new(&dir)).unwrap();
        let auth = texts.authenticated().unwrap();
        // A text that reads the H6 tables binds only in a session that installed them: off the
        // card the summing text stands in for it with the same operands (the checks here see
        // only the tensors).
        let sum = &kernels::DEFS[kernels::K::Sum as usize];
        let sum_text = std::fs::read(std::path::Path::new(&dir).join(sum.file)).unwrap();
        let stand_in: Vec<_> = kernels::DEFS
            .iter()
            .zip(&auth)
            .map(|(def, a)| {
                a.needs_h6().then(|| {
                    g2cf_exec::tpc::KernelSpec {
                        text_sha384: sum.pin,
                        operands: def.operands,
                        scalar_words: def.scalars,
                        validate: def.validate,
                    }
                    .authenticate(g2cf_exec::kernel::Kernel::elf(&sum_text, ".text").unwrap())
                    .unwrap()
                })
            })
            .collect();
        for max_ctx in [1, 4, 16, 256].map(|n| n * IK_CHUNK) {
            let mut d = routed(1);
            d.chunk = plan::chunk_rows(&d, max_ctx);
            let nch = plan::chunks(&d, max_ctx);
            let g = try_build_step_graph(&d, max_ctx, nch, 1, &[]).unwrap();
            let l = plan::step_lower(&g).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
            let code = arena.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
            let mut persistent = BTreeMap::new();
            for b in l.buffers.iter().filter(|b| b.persistent) {
                persistent.insert(b.name.clone(), arena.persistent(b.bytes, bind::ALIGN).unwrap());
            }
            let area = arena.persistent(bind::ALIGN, bind::ALIGN).unwrap();
            let buffers = [arena.backing()];
            let spans = bind::spans(&l, &persistent, area).unwrap();
            let edges = bind::edges(&l, &spans).unwrap();
            let ps = program::programs(&l, &spans).unwrap();
            for p in &ps {
                let nodes = program::nodes(&l, &spans, &edges, p, &mut |op, call, t| {
                    let k = call.kernel as usize;
                    stand_in[k]
                        .as_ref()
                        .unwrap_or(&auth[k])
                        .launch(&buffers, code, t, &call.scalars, call.space, Cache::Prefetch)
                        .map(Operation::Tpc)
                        .map_err(|e| format!("{}: {e:?}", op.node))
                })
                .unwrap();
                let n = nodes.len();
                let nodes = Dag::with_tiled_reuse(nodes, &buffers, &p.reuse)
                    .unwrap_or_else(|e| panic!("step nch={nch} ops {:?} ({n} nodes): {e:?}", p.ops));
                // The list schedule's order: the constructor finds the same waits in it.
                let times = program::times(&l, &spans, p).unwrap();
                let t = std::time::Instant::now();
                let order = direct_list::choose(&nodes, &times).unwrap().expect("a better order");
                let took = t.elapsed();
                let graph: Vec<usize> = (0..n).collect();
                let est = |o: &[usize]| direct_list::estimate(&nodes, &times, o).unwrap() as f64 / 1e4;
                eprintln!("step nch={nch} ops {:?}: modelled {:.2} ms in the graph's order, {:.2} listed, chosen in {took:?}", p.ops, est(&graph), est(&order));
                assert!(est(&order) < est(&graph));
                let (listed, _) = direct_list::reissue(nodes, &times, &order).unwrap();
                let waits: Vec<Vec<usize>> = listed.iter().map(|n| n.after.clone()).collect();
                let checked = Dag::with_tiled_dependencies(listed, &buffers).unwrap();
                assert!(checked.iter().zip(&waits).all(|(n, w)| {
                    let mut got = n.after.clone();
                    got.sort_unstable();
                    got == *w
                }));
            }
            eprintln!(
                "step nch={nch}: {} programs, nodes {:?}, rewrites {:?}",
                ps.len(),
                ps.iter().map(|p| p.nodes).collect::<Vec<_>>(),
                ps.iter().map(|p| p.reuse.len()).collect::<Vec<_>>()
            );
        }
        // Every prompt graph use, bound as the runtime binds it: the plan's named buffers and the
        // tile's rows.
        for max_ctx in [4 * IK_CHUNK, 256 * IK_CHUNK] {
            let mut d = routed(256);
            d.chunk = plan::chunk_rows(&d, max_ctx);
            let widest = plan::chunks(&d, max_ctx);
            let p = plan::fit(&d, max_ctx, u64::MAX).unwrap();
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, 96 << 30).unwrap();
            let code = arena.persistent(KERNEL_BYTES, KERNEL_BYTES).unwrap();
            let bufs: BTreeMap<String, _> =
                p.buffers.iter().map(|(n, &b)| (n.clone(), arena.persistent(b, bind::ALIGN).unwrap())).collect();
            let rows = runtime::Rows::carve(&d, p.tile, &mut |b| arena.persistent(b, bind::ALIGN).map_err(|e| e.to_string()))
                .unwrap();
            let scratch = arena.persistent(p.scratch, bind::ALIGN).unwrap();
            let buffers = [arena.backing()];
            let mut keys = vec![PromptKey::Embed(256), PromptKey::Embed(8), PromptKey::Final(256), PromptKey::Head(255)];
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
            let mut shared = std::collections::BTreeSet::new();
            for key in keys {
                let (l, what) = runtime::prompt_graph(&d, max_ctx, key).unwrap();
                let names = runtime::prompt_names(&rows, &bufs, &d, key, &l).unwrap();
                let spans = bind::spans(&l, &names, scratch).unwrap();
                let edges = bind::edges(&l, &spans).unwrap();
                for prog in program::programs(&l, &spans).unwrap() {
                    let nodes = program::nodes(&l, &spans, &edges, &prog, &mut |op, call, t| {
                        let k = call.kernel as usize;
                        stand_in[k]
                            .as_ref()
                            .unwrap_or(&auth[k])
                            .launch(&buffers, code, t, &call.scalars, call.space, Cache::Prefetch)
                            .map(Operation::Tpc)
                            .map_err(|e| format!("{}: {e:?}", op.node))
                    })
                    .unwrap();
                    most = most.max(nodes.len());
                    if share::is_shared(&l, &prog.ops) {
                        shared.insert(share::content(&l, &spans, &edges, &prog));
                    }
                    Dag::with_tiled_reuse(nodes, &buffers, &prog.reuse).unwrap_or_else(|e| panic!("{what}: {e:?}"));
                }
            }
            // The expert products of every application of a tile are one program (the attention of a
            // wide context is another).
            eprintln!("prompt graphs at {max_ctx}: at most {most} nodes in a program, {} shared programs", shared.len());
            assert!(!shared.is_empty());
        }
    }
}


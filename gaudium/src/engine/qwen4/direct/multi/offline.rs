//! The command pages of programs, counted on the host: the SDK builds them against an address map
//! made up for it, and nothing reaches a card.
use super::*;
use g2cf_exec::{
    packets::{
        dag::{CompactOwner, Dag},
        SyncPool,
    },
    tpc::{KernelSpec, KERNEL_BYTES},
};
use g2cf_proto::mme_indirect::{CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_SRAM_B};

/// Memory for the programs of plan `p` that no card backs.
pub(super) struct Desk {
    programs: Arena,
    data: Arena,
    pub(super) model: Span,
    pub(super) scratch: Span,
    pub(super) sram: Span,
    pub(super) id_lines: Span,
    /// The route words of the plan's own steps, and room for those of others.
    pub(super) words: Span,
    pub(super) routes: Span,
    commands: Span,
    /// The pool of run tables, which no program reads or writes itself.
    table: Span,
}

/// What a section takes: its command pages, its operations, the records of its run tables, and the
/// programs it came apart into.
#[derive(Clone, Copy, Debug)]
pub(super) struct Taken {
    pub(super) core: bool,
    pub(super) pages: usize,
    pub(super) ops: usize,
    pub(super) records: usize,
    pub(super) programs: usize,
}

impl Desk {
    /// Room for `p` with `scratch` bytes of working memory.
    pub(super) fn new(p: &RowsPlan, scratch: u64) -> Result<Self> {
        Self::of(p, p.layout.bytes(), scratch)
    }

    /// The same with `model` bytes of weights and caches, those of all lanes of a load.
    pub(super) fn of(p: &RowsPlan, model: u64, scratch: u64) -> Result<Self> {
        // the scheduler reads commands in its window 5, and code lies apart from the data
        let mut programs = Arena::hbm(0x1001_6000_5000_0000, 1 << 28)?;
        let mut data = Arena::hbm(0x1001_6000_6000_0000, 128 << 30)?;
        let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing();
        Ok(Self {
            model: data.persistent(model, CACHE_LINE)?,
            scratch: data.persistent(scratch, CACHE_LINE)?,
            sram,
            id_lines: data.persistent(line_bytes(p.rows), CACHE_LINE)?,
            commands: programs.persistent(128 << 20, 1 << 21)?,
            // (route words and run tables share one window of 256 MiB)
            words: programs.persistent(route_bytes(p)?, CACHE_LINE)?,
            routes: programs.persistent(ROUTE_ARENA, CACHE_LINE)?,
            table: programs.persistent(512 << 10, 4096)?,
            programs,
            data,
        })
    }

    /// The pages of each of `sections`, whose kernels `lib` holds. Every operation goes through
    /// the checks of a launch and of its program, as on a card. A kernel with special functions, whose tables a session owns,
    /// is launched by its own contract on the code of another one.
    pub(super) fn count(&mut self, sections: &[Section<'_>], lib: &Library, rows: u64) -> Result<Vec<Taken>> {
        let mut auth = lib.authenticate(rows::Rows::new(rows.min(8) as u32)?)?;
        let used = |name: &str| sections.iter().flat_map(|s| s.ops).any(|op| matches!(op, Work::Kernel(k, ..) if k.file == name));
        auth.retain(|&name, _| used(name));
        window::pack(sections.iter().flat_map(|s| s.ops), &auth)?;
        let mut code = BTreeMap::new();
        for name in auth.keys() {
            code.insert(*name, self.programs.persistent(KERNEL_BYTES, KERNEL_BYTES)?);
        }
        let (buffers, owned) = (
            [self.data.backing(), self.sram, self.words, self.routes],
            [self.data.backing(), self.sram, self.programs.backing()],
        );
        let plain = auth.iter().filter(|(_, k)| !k.needs_h6()).map(|(n, _)| &lib.0[n]);
        let plain = plain.into_iter().find(|i| Kernel::elf(&i.1, ".text").is_ok_and(|k| i.0.spec.authenticate(k).is_ok()));
        let plain = plain.ok_or("no kernel without special functions")?;
        for (name, k) in auth.iter_mut().filter(|(_, k)| k.needs_h6()) {
            let contract = KernelSpec { text_sha384: plain.0.spec.text_sha384, ..lib.0[name].0.spec };
            *k = contract.authenticate(Kernel::elf(&plain.1, ".text")?).map_err(|e| format!("the contract of {name}: {e}"))?;
        }
        let kernels: Vec<_> = auth.iter().map(|(n, k)| (code[n], k)).collect();
        let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 128, 640, 512)?;
        let commands = self.commands;
        let owner = CompactOwner { table: self.table, depth: 128, caps: CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES };
        let (mut out, mut tiles) = (vec![], PIECE_TILES);
        for section in sections {
            let build = |_: &mut (), section: &Section<'_>| -> Result<(usize, usize, usize)> {
                let mut all: Vec<Node> = vec![];
                for (i, (w, after)) in section.ops.iter().zip(section.controls()).enumerate() {
                    let op = match w {
                        Work::Matrix(op) => op.clone(),
                        Work::Routed(train, _) => Operation::CompactMme(train.clone()),
                        Work::Kernel(p, args, scalars) => Operation::Tpc(
                            auth[p.file]
                                .launch(&owned, code[p.file], args, scalars, p.space, Cache::Prefetch)
                                .map_err(|e| format!("{} ({}): {e}", section.labels[i], p.file))?,
                        ),
                    };
                    all.push(Node { op, after });
                }
                let n = all.len();
                if n == 0 {
                    return Ok((0, 0, 0));
                }
                if !section.reuse.is_empty() {
                    let ready = Dag::with_tiled_reuse(all, &buffers, &section.reuse).map_err(|e| format!("dependencies of {}: {e}", section.labels[0]))?;
                    let pages = Dag::tiled_window_pages(&ready, &section.reuse, 128).map_err(|e| format!("windows of {}: {e}", section.labels[0]))?;
                    return Ok((pages, n, 0));
                }
                let again = |n: usize| all[..n].iter().map(|node| Node { op: node.op.clone(), after: node.after.clone() }).collect::<Vec<_>>();
                let ready = Dag::with_tiled_dependencies(again(n), &buffers).map_err(|e| {
                    // (the first operation that the SDK does not take behind those before it)
                    let (mut good, mut bad) = (0, n);
                    while bad - good > 1 {
                        let mid = (good + bad) / 2;
                        if Dag::with_tiled_dependencies(again(mid), &buffers).is_ok() { good = mid } else { bad = mid }
                    }
                    let what = match &section.ops[bad - 1] { Work::Kernel(p, a, _) => format!("{} {a:x?}", p.file), w => format!("{:x?}", w.operands()) };
                    format!("dependencies of {}: {e}: {what}", section.labels[bad - 1])
                })?;
                let dag = Dag::new_tiled_mixed_routed(&ready, &buffers, commands, &kernels, &pool, owner).map_err(|e| format!("graph: {e}"))?;
                // (what the session answers: a program without routed products publishes once)
                let records = dag.compact_records();
                if records.is_none() && dag.increments() >= owner.depth {
                    return Err(g2cf_exec::packets::PacketError::Completion.into());
                }
                Ok((dag.command_pages(), n, records.unwrap_or(0) as usize))
            };
            let parts = section.in_pieces(&mut (), &mut tiles, build, |_, _| Ok(()))?;
            let sum = |f: fn(&(usize, usize, usize)) -> usize| parts.iter().map(f).sum();
            out.push(Taken { core: section.core, pages: sum(|v| v.0), ops: sum(|v| v.1), records: sum(|v| v.2), programs: parts.len() });
        }
        Ok(out)
    }
}

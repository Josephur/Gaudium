//! What the on-card encoders share: a program's operations with the edges their data needs, the
//! launches of a kernel table, and copies. An encoder runs the same programs for every layer; a copy
//! brings each layer's weights to where they read them.
use crate::engine::direct_abi::TableKernels;
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    packets::{
        dag::{EdmaTransfer, Node, Operation},
        PacketError,
    },
    runtime::dag::{DagBinder, DagSession, PreparedDag},
    tpc::{Element, IndexSpace, Tensor},
};

pub(crate) type Error = Box<dyn std::error::Error>;
pub(crate) type Result<T> = std::result::Result<T, Error>;

/// TPC cores of a Gaudi 2.
pub(crate) const CORES: u32 = 24;
/// Bytes of one copy operation.
pub(crate) const COPY_BYTES: u64 = 8 << 20;

/// The rows `at .. at + rows` of a dense matrix of `width` elements of `el` bytes a row.
pub(crate) fn rows_of(s: Span, width: u32, el: u64, at: u32, rows: u32) -> Result<Span> {
    let row = u64::from(width) * el;
    Ok(s.subspan(u64::from(at) * row, u64::from(rows) * row)?)
}

/// Binds the launches of one program.
pub(crate) enum Bind<'a, 'b> {
    Card(&'a DagBinder<'b>, &'a TableKernels<'a>),
    /// Checks every launch against its contract and writes it down, without a card.
    #[cfg(test)]
    Host(&'a tests::Launches),
    #[cfg(test)]
    Checked(&'a tests::Check<'a>),
}

impl Bind<'_, '_> {
    pub(crate) fn launch(&self, kernel: usize, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Operation> {
        match self {
            Self::Card(b, k) => Ok(Operation::Tpc(k.launch(b, kernel, views, scalars, space)?)),
            #[cfg(test)]
            Self::Host(all) => all.launch(kernel, views, scalars, space),
            #[cfg(test)]
            Self::Checked(bind) => bind(kernel, views, scalars, space),
        }
    }
}

/// A program's operations with the edges their data needs. The score slots are written again
/// and again: a write waits for every earlier access to its bytes, a read for the last writes.
#[derive(Default)]
pub(crate) struct Graph {
    pub(crate) nodes: Vec<Node>,
    pub(crate) seen: Vec<(usize, Span, bool)>,
}

impl Graph {
    // TODO(rusty-bends-overhaul): two accesses to one byte of which one is a write are ordered
    // by a path of edges.
    pub(crate) fn push(&mut self, op: Operation, reads: &[Span], writes: &[Span]) {
        let id = self.nodes.len();
        let mut after: Vec<usize> = Vec::new();
        let mut covered = Vec::new();
        let mut open = Vec::new();
        for &(node, span, wrote) in self.seen.iter().rev() {
            let hit = writes.iter().any(|w| w.overlaps(span))
                || wrote && reads.iter().any(|r| r.overlaps(span));
            if !hit || after.last() == Some(&node) {
                continue;
            }
            // Visits run newest first. Mark each selected predecessor and its
            // ancestors once, even when paths repeatedly split and rejoin.
            // A single predecessor needs no traversal or scratch.
            if let Some(&last) = after.last() {
                if covered.is_empty() {
                    covered.resize(id, false);
                }
                open.push(last);
                while let Some(at) = open.pop() {
                    if !std::mem::replace(&mut covered[at], true) {
                        open.extend_from_slice(&self.nodes[at].after);
                    }
                }
                if covered[node] {
                    continue;
                }
            }
            after.push(node);
        }
        self.nodes.push(Node { op, after });
        self.seen.extend(reads.iter().map(|&s| (id, s, false)));
        self.seen.extend(writes.iter().map(|&s| (id, s, true)));
    }
}

/// The operations that copy `from` to `to`.
// TODO(rusty-bends-overhaul): the pieces cover `from` exactly once, at the same offsets in `to`.
pub(crate) fn copies(from: Span, to: Span) -> Result<Vec<Node>> {
    if from.bytes() != to.bytes() {
        return Err("a copy between buffers of different size".into());
    }
    (0..from.bytes())
        .step_by(COPY_BYTES as usize)
        .map(|at| {
            let len = COPY_BYTES.min(from.bytes() - at);
            let op = EdmaTransfer::linear(from.subspan(at, len)?, to.subspan(at, len)?, u32::try_from(len)?, Element::Bf16)?;
            Ok(Node { op: Operation::Edma(op), after: vec![] })
        })
        .collect()
}

/// The program that runs a graph, in tiled windows: it may write the bytes of `reuse` again and again.
/// A session with routed matrix-engine firmware takes it as any other does.
pub(crate) fn prepare(
    session: &mut DagSession,
    kernels: &TableKernels<'_>,
    reuse: &[Span],
    build: impl Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>,
) -> Result<PreparedDag> {
    let graph = |b: &DagBinder<'_>| {
        let mut g = Graph::default();
        build(&Bind::Card(b, kernels), &mut g).map(|()| g).map_err(|e| e.to_string())
    };
    Ok(session.prepare_tiled_windows_reusing(reuse, |b| b.with_tiled_reuse(graph(b)?.nodes, reuse))?)
}

/// An index space over `grid` from its origin, in boxes of `bx`.
pub(crate) fn space(grid: [u32; 2], bx: [u32; 2]) -> IndexSpace {
    IndexSpace {
        base: [0; 5],
        grid: [grid[0], grid[1], 1, 1, 1],
        box_size: [bx[0], bx[1], 1, 1, 1],
        first_tpc: 0,
    }
}

/// The rows of a launch split over the cores.
pub(crate) fn rows_space(rows: u32) -> IndexSpace {
    space([rows, 1], [rows.div_ceil(CORES), 1])
}

/// Each tensor is a dense, line-aligned view of the given dimensions, the index space covers
/// exactly `grid`, and an output shares no byte with another operand.
pub(crate) fn exact(
    t: &[Tensor],
    dims: &[(Element, &[u32])],
    outputs: usize,
    grid: [u32; 2],
    sp: &IndexSpace,
) -> std::result::Result<(), PacketError> {
    let dense = |t: &Tensor, el: Element, d: &[u32]| {
        let bytes = d.iter().try_fold(el.bytes(), |p, &s| p.checked_mul(u64::from(s)));
        d.iter().all(|&s| s > 0)
            && t.buffer.address().is_multiple_of(CACHE_LINE)
            && bytes == Some(t.buffer.bytes())
            && Tensor::dense(t.buffer, d).ok() == Some(*t)
    };
    let first_output = dims.len() - outputs;
    let pass = t.len() == dims.len()
        && t.iter().zip(dims).all(|(t, &(el, d))| dense(t, el, d))
        && sp.base == [0; 5]
        && sp.grid == [grid[0], grid[1], 1, 1, 1]
        && (first_output..t.len()).all(|o| (0..o).all(|i| !t[o].buffer.overlaps(t[i].buffer)));
    if pass { Ok(()) } else { Err(PacketError::Job) }
}

/// Hands out the buffers of a layout, front to back.
pub(crate) struct Take {
    pub(crate) from: Span,
    pub(crate) used: u64,
}

impl Take {
    // TODO(rusty-bends-overhaul): spans handed out are disjoint, line-aligned and inside `from`.
    pub(crate) fn take(&mut self, elements: u32, rows: u32, el: u64) -> Result<Span> {
        let bytes = u64::from(elements) * u64::from(rows) * el;
        let span = self.from.subspan(self.used, bytes)?;
        self.used = (self.used + bytes).next_multiple_of(128);
        Ok(span)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::direct_abi::TableKernel;
    use g2cf_exec::arena::Arena;
    use std::cell::RefCell;

    pub(super) type Check<'a> = dyn Fn(usize, &[(Span, &[u32])], &[u32], IndexSpace) -> Result<Operation> + 'a;

    /// Run the real tiled dependency and signalling checks, including the TPC reads
    /// and writes which a transcript's placeholder copies cannot represent.
    pub(crate) fn check_tiled(
        table: &'static [TableKernel], buffers: &[Span], reuse: &[Span],
        build: impl FnOnce(&Bind<'_, '_>, &mut Graph) -> Result<()>,
    ) -> Result<()> {
        use crate::engine::direct_abi::host_table;
        use g2cf_exec::{packets::dag::Dag, tpc::{Cache, KERNEL_BYTES}};
        let code = host_table(table, None)?;
        let window = Arena::hbm(0x1001_6010_0000_0000, KERNEL_BYTES)?.backing();
        let mut owned = buffers.to_vec();
        owned.push(window);
        let launch = |i: usize, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace| {
            let args = views.iter().map(|&(s, d)| Tensor::dense(s, d)).collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(Operation::Tpc(code[i].launch(&owned, window, &args, scalars, space, Cache::Prefetch)?))
        };
        let mut graph = Graph::default();
        build(&Bind::Checked(&launch), &mut graph)?;
        let nodes = Dag::with_tiled_reuse(graph.nodes, &owned, reuse)?;
        assert!(Dag::tiled_window_pages(&nodes, reuse, 128)? > 0);
        Ok(())
    }

    /// The kernel launches of programs built without a card.
    pub(crate) struct Launches {
        pub(crate) table: &'static [TableKernel],
        pub(crate) all: RefCell<Vec<String>>,
    }

    impl Launches {
        /// The launch passes its kernel's contract. A copy stands in for it: it completes with as many
        /// credits.
        pub(crate) fn launch(&self, kernel: usize, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Operation> {
            let def = &self.table[kernel];
            let tensors = views.iter().map(|&(s, d)| Tensor::dense(s, d)).collect::<std::result::Result<Vec<_>, _>>()?;
            assert_eq!((tensors.len(), scalars.len()), (def.operands.len(), def.scalars), "{}", def.file);
            (def.validate)(&tensors, scalars, &space).map_err(|e| format!("{}: {e}", def.file))?;
            self.all.borrow_mut().push(format!("{} {tensors:?} {scalars:?} {space:?}", def.file));
            let line = views[0].0.subspan(0, 128)?;
            Ok(Operation::Edma(EdmaTransfer::linear(line, line_beside(line), 128, Element::Bf16)?))
        }
    }

    /// A program as text: its products, launches and edges.
    pub(crate) fn told(table: &'static [TableKernel], what: &str, build: &dyn Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>) -> String {
        let all = Launches { table, all: RefCell::default() };
        let mut g = Graph::default();
        build(&Bind::Host(&all), &mut g).unwrap_or_else(|e| panic!("{what}: {e}"));
        let products = g.nodes.iter().map(|n| match &n.op {
            Operation::Gemm(g) => format!("{g:?} {:?}", n.after),
            Operation::Fp32(g) => format!("{g:?} {:?}", n.after),
            _ => format!("launch {:?}", n.after),
        });
        format!("{what} [0]\n{}\n{}\n", products.collect::<Vec<_>>().join("\n"), all.all.borrow().join("\n"))
    }

    #[test]
    fn repeated_forks_keep_only_the_nearest_conflicts_on_each_path() {
        let mut mem = Arena::hbm(0x1001_6000_8000_0000, 4096).unwrap();
        let [left, right, other] = [(); 3].map(|_| mem.persistent(128, 128).unwrap());
        let op = || Operation::Edma(EdmaTransfer::linear(left, right, 128, Element::Bf16).unwrap());
        let mut graph = Graph::default();
        graph.push(op(), &[], &[other]);
        graph.push(op(), &[], &[left, right]);
        for _ in 0..64 {
            let parent = graph.nodes.len() - 1;
            graph.push(op(), &[left], &[]);
            graph.push(op(), &[right], &[]);
            graph.push(op(), &[], &[left, right]);
            assert_eq!(graph.nodes[parent + 3].after, [parent + 2, parent + 1]);
        }
        // The old walk searched every path back through the forks to
        // rule out an edge to the unrelated first node.
        let last = graph.nodes.len() - 1;
        graph.push(op(), &[left, right, other], &[]);
        assert_eq!(graph.nodes.last().unwrap().after, [last, 0]);
    }

    fn line_beside(line: Span) -> Span {
        // The host stand-in for a score kernel may read SRAM. Flip the
        // bottom line bit inside the same aligned pair, as HBM VAs do
        // not describe this address space.
        let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
        if sram.contains(line) {
            return sram.subspan((line.address() - sram.address()) ^ 128, 128).unwrap();
        }
        Arena::hbm(line.address() ^ (1 << 38), 4096).unwrap().backing().subspan(0, 128).unwrap()
    }
}

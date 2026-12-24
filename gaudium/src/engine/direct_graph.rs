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

/// Completion credits one program may take of a completion group's 128, and those one operation
/// takes at most: one per tile, or a kernel's signal and the barrier in front of it.
pub(crate) const CREDITS: u32 = 120;

pub(crate) fn credits_of(op: &Operation) -> u32 {
    match op {
        Operation::Gemm(g) => g.tile_count(),
        Operation::Fp32(g) => g.tile_count(),
        _ => 2,
    }
}

fn shared_bytes(a: Span, b: Span) -> u64 {
    let end = (a.address() + a.bytes()).min(b.address() + b.bytes());
    end.saturating_sub(a.address().max(b.address()))
}

/// How a session takes an encoder's programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    /// Tiled windows: one program for a layer, which writes its score slots again and again.
    Windows,
    /// Without tiled windows a program writes every byte once and completes within one group of
    /// credits, so a graph is cut into several.
    Cut,
}

/// Binds the launches of one program.
pub(crate) enum Bind<'a, 'b> {
    Card(&'a DagBinder<'b>, &'a TableKernels<'a>),
    /// Checks every launch against its contract and writes it down, without a card.
    #[cfg(test)]
    Host(&'a tests::Launches),
}

impl Bind<'_, '_> {
    pub(crate) fn launch(&self, kernel: usize, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Operation> {
        match self {
            Self::Card(b, k) => Ok(Operation::Tpc(k.launch(b, kernel, views, scalars, space)?)),
            #[cfg(test)]
            Self::Host(all) => all.launch(kernel, views, scalars, space),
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
        for &(node, span, wrote) in self.seen.iter().rev() {
            let hit = writes.iter().any(|w| w.overlaps(span))
                || wrote && reads.iter().any(|r| r.overlaps(span));
            if hit && !after.contains(&node) && !after.iter().any(|&a| self.reaches(a, node)) {
                after.push(node);
            }
        }
        self.nodes.push(Node { op, after });
        self.seen.extend(reads.iter().map(|&s| (id, s, false)));
        self.seen.extend(writes.iter().map(|&s| (id, s, true)));
    }

    /// The end of the program that starts at node `from`: as many nodes as complete within
    /// [`CREDITS`], write no byte an earlier one of them reads or writes, and read bytes that
    /// either all or none of were written in the program.
    // TODO(rusty-bends-overhaul): consecutive cuts cover every node once, in order; in no program
    // is an access to a byte followed by a write to it, and no read is written in part.
    pub(crate) fn cut(&self, from: usize) -> usize {
        let mut credits = 0;
        let mut held: Vec<(Span, bool)> = Vec::new();
        for at in from..self.nodes.len() {
            credits += credits_of(&self.nodes[at].op);
            let own: Vec<_> = self.seen.iter().filter(|a| a.0 == at).map(|a| (a.1, a.2)).collect();
            let clash = own.iter().any(|&(span, write)| {
                let hits = held.iter().filter(|h| h.0.overlaps(span));
                if write {
                    return hits.count() > 0;
                }
                let written: u64 = hits.filter(|h| h.1).map(|h| shared_bytes(h.0, span)).sum();
                written != 0 && written != span.bytes()
            });
            if at > from && (credits > CREDITS || clash) {
                return at;
            }
            held.extend(own);
        }
        self.nodes.len()
    }

    /// Whether `to` is an ancestor of `from`.
    fn reaches(&self, from: usize, to: usize) -> bool {
        let mut open = vec![from];
        while let Some(at) = open.pop() {
            if at == to {
                return true;
            }
            open.extend(self.nodes[at].after.iter().copied().filter(|&p| p >= to));
        }
        false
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

/// The programs that run a graph in order: one, or as many as the session's rules need.
pub(crate) fn prepare(
    session: &mut DagSession,
    kernels: &TableKernels<'_>,
    mode: Mode,
    reuse: &[Span],
    build: impl Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>,
) -> Result<Vec<PreparedDag>> {
    let graph = |b: &DagBinder<'_>| {
        let mut g = Graph::default();
        build(&Bind::Card(b, kernels), &mut g).map(|()| g).map_err(|e| e.to_string())
    };
    if mode == Mode::Windows {
        return Ok(vec![session.prepare_tiled_windows_reusing(reuse, |b| b.with_tiled_reuse(graph(b)?.nodes, reuse))?]);
    }
    let mut out = Vec::new();
    let mut from = 0;
    loop {
        let mut left = false;
        out.push(session.prepare_grouped(|b| {
            let g = graph(b)?;
            let end = g.cut(from);
            left = end < g.nodes.len();
            let part = g.nodes.into_iter().skip(from).take(end - from).map(|mut n| {
                // what an earlier program ran is complete
                n.after.retain(|&a| a >= from);
                n.after.iter_mut().for_each(|a| *a -= from);
                n
            });
            let part = part.collect();
            from = end;
            Ok(part)
        })?);
        if !left {
            return Ok(out);
        }
    }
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

    /// A program as text: its cuts, products, launches and edges.
    pub(crate) fn told(table: &'static [TableKernel], mode: Mode, what: &str, build: &dyn Fn(&Bind<'_, '_>, &mut Graph) -> Result<()>) -> String {
        let all = Launches { table, all: RefCell::default() };
        let mut g = Graph::default();
        build(&Bind::Host(&all), &mut g).unwrap_or_else(|e| panic!("{what}: {e}"));
        let mut cuts = vec![0];
        while mode == Mode::Cut && *cuts.last().unwrap() < g.nodes.len() {
            cuts.push(g.cut(*cuts.last().unwrap()));
        }
        let products = g.nodes.iter().map(|n| match &n.op {
            Operation::Gemm(g) => format!("{g:?} {:?}", n.after),
            Operation::Fp32(g) => format!("{g:?} {:?}", n.after),
            _ => format!("launch {:?}", n.after),
        });
        format!("{what} {cuts:?}\n{}\n{}\n", products.collect::<Vec<_>>().join("\n"), all.all.borrow().join("\n"))
    }

    fn line_beside(line: Span) -> Span {
        Arena::hbm(line.address() ^ (1 << 38), 4096).unwrap().backing().subspan(0, 128).unwrap()
    }
}

//! Check both orders against the planner and the kernel operand contracts, independently
//! of the scheduler's ready queues and the SDK's dependency inference.
pub(super) mod chain;
use super::*;
use g2cf_exec::{
    packets::dag::{Node, Operation},
    tpc::Operand,
};
use std::cell::RefCell;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct View {
    start: u64,
    end: u64,
    write: bool,
}

/// A launch as it was asked for.
pub(super) struct Call {
    pub file: &'static str,
    pub scalars: Vec<u32>,
    pub tensors: Vec<Operands>,
}

pub(super) struct Operands {
    pub at: u64,
    pub bytes: u64,
    /// The sizes up to the last one above 1.
    pub dims: Vec<u32>,
    pub write: bool,
}

#[derive(Default)]
pub(super) struct Trace {
    views: RefCell<Vec<Vec<View>>>,
    files: RefCell<Vec<&'static str>>,
    calls: Option<RefCell<Vec<Call>>>,
}

impl Trace {
    pub(super) fn with_calls() -> Self {
        Self { calls: Some(RefCell::default()), ..Self::default() }
    }

    pub(super) fn into_calls(self) -> Vec<Call> {
        self.calls.unwrap().into_inner()
    }

    pub(super) fn record(
        &self,
        file: &'static str,
        operands: &[Operand],
        scalars: &[u32],
        tensors: impl ExactSizeIterator<Item = Tensor> + Clone,
    ) {
        assert_eq!(operands.len(), tensors.len());
        if let Some(calls) = &self.calls {
            let tensors = operands.iter().zip(tensors.clone()).map(|(op, t)| {
                let (Operand::Input(e) | Operand::Output(e)) = op;
                let dims = t.size.iter().rposition(|&n| n > 1).map_or(1, |i| i + 1);
                let cells: u64 = t.size.iter().map(|&n| u64::from(n)).product();
                assert_eq!(t.stride[dims - 1..dims], [t.size[..dims - 1].iter().product::<u32>()], "{file} is dense");
                Operands {
                    at: t.buffer.address(),
                    bytes: cells * e.bytes(),
                    dims: t.size[..dims].to_vec(),
                    write: matches!(op, Operand::Output(_)),
                }
            });
            calls.borrow_mut().push(Call { file, scalars: scalars.to_vec(), tensors: tensors.collect() });
        }
        self.files.borrow_mut().push(file);
        self.views.borrow_mut().push(
            operands
                .iter()
                .zip(tensors)
                .map(|(op, t)| {
                    let (element, write) = match op {
                        Operand::Input(e) => (e, false),
                        Operand::Output(e) => (e, true),
                    };
                    let last: u64 = t
                        .size
                        .into_iter()
                        .zip(t.stride)
                        .map(|(n, s)| u64::from(n - 1) * u64::from(s))
                        .sum();
                    let bytes = (last + 1) * element.bytes();
                    assert!(bytes <= t.buffer.bytes());
                    let start = t.buffer.address();
                    View {
                        start,
                        end: start + bytes,
                        write,
                    }
                })
                .collect(),
        );
    }
}

fn matrices(op: &Operation) -> [(u64, u64); 3] {
    match op {
        Operation::Gemm(g) => g.matrix_spans(),
        Operation::Fp32(g) => g.matrix_spans(),
        Operation::DenseF32(g) => g.matrix_spans(),
        Operation::Reduction(g) => g.matrix_spans(),
        _ => panic!("unexpected compute operation"),
    }
}

fn operands(op: &Operation, tpc: &mut impl Iterator<Item = Vec<View>>) -> Vec<View> {
    match op {
        Operation::Tpc(_) => tpc.next().unwrap(),
        op => matrices(op)
            .into_iter()
            .enumerate()
            .map(|(k, (start, len))| View {
                start,
                end: start + len,
                write: k == 2,
            })
            .collect(),
    }
}

fn same(a: &Operation, b: &Operation) -> bool {
    match (a, b) {
        (Operation::Tpc(x), Operation::Tpc(y)) => {
            x.program() == y.program() && x.context() == y.context()
        }
        (Operation::Gemm(x), Operation::Gemm(y)) => x == y,
        (Operation::Fp32(x), Operation::Fp32(y)) => x == y,
        (Operation::DenseF32(x), Operation::DenseF32(y)) => x == y,
        (Operation::Reduction(x), Operation::Reduction(y)) => x == y,
        _ => false,
    }
}

// Identify each occurrence by the actual descriptors and its already identified parents.
// Identical repeated operations may have different predecessors.
pub(super) fn permutation(wired: &[Node], issued: &[Node]) -> Vec<usize> {
    assert_eq!(wired.len(), issued.len());
    let mut used = vec![false; wired.len()];
    let mut old = Vec::new();
    let mut first = 0;
    for node in issued {
        let parents: Vec<usize> = node.after.iter().map(|&p| old[p]).collect();
        let i = (first..wired.len())
            .find(|&i| !used[i] && wired[i].after == parents && same(&wired[i].op, &node.op))
            .expect("operation or dependency changed");
        used[i] = true;
        old.push(i);
        while first < used.len() && used[first] {
            first += 1;
        }
    }
    old
}

/// Whether every two steps of a program that touch the same bytes `(address, bytes, written)` wait for
/// one another.
pub(super) fn ordered(nodes: &[Node], accesses: impl Iterator<Item = Vec<(u64, u64, bool)>>) -> Result<(), String> {
    let view = |(start, bytes, write)| View { start, end: start + bytes, write };
    let views: Vec<Vec<View>> = accesses.map(|a| a.into_iter().map(view).collect()).collect();
    check_history(nodes, &(0..nodes.len()).collect::<Vec<_>>(), &views)
}

// All conflicts in the original memory history, including across a removed drain,
// must be ordered by a path in the issued DAG. No same-queue ordering is assumed.
fn check_history(issued: &[Node], old: &[usize], views: &[Vec<View>]) -> Result<(), String> {
    let mut ancestors: Vec<Vec<u64>> = Vec::new();
    for (i, node) in issued.iter().enumerate() {
        let mut row = vec![0u64; issued.len().div_ceil(64)];
        for &p in &node.after {
            assert!(p < i);
            row[p / 64] |= 1 << (p % 64);
            for (word, bits) in row.iter_mut().zip(&ancestors[p]) {
                *word |= bits;
            }
        }
        for j in 0..i {
            if old[j] < old[i] && row[j / 64] & (1 << (j % 64)) != 0 {
                continue;
            }
            for a in &views[old[j]] {
                for b in &views[old[i]] {
                    if (a.write || b.write) && a.end > b.start && b.end > a.start {
                        return Err(format!(
                            "unordered or reversed access {} -> {}: {a:?} {b:?}",
                            old[j], old[i]
                        ));
                    }
                }
            }
        }
        ancestors.push(row);
    }
    Ok(())
}

#[test]
fn verifier_rejects_missing_and_reversed_waits_even_for_partial_aliases() {
    use crate::engine::nemochonk::cards::decode_cache::dummy_launch;
    let node = Node {
        op: Operation::Tpc(dummy_launch().unwrap()),
        after: vec![],
    };
    let mut nodes = [node.clone(), node];
    for (first, second) in [(true, false), (false, true), (true, true), (false, false)] {
        let views = [
            vec![View {
                start: 0,
                end: 256,
                write: first,
            }],
            vec![View {
                start: 128,
                end: 384,
                write: second,
            }],
        ];
        nodes[1].after.clear();
        assert_eq!(
            check_history(&nodes, &[0, 1], &views).is_err(),
            first || second
        );
        nodes[1].after.push(0);
        assert_eq!(
            check_history(&nodes, &[1, 0], &views).is_err(),
            first || second
        );
        check_history(&nodes, &[0, 1], &views).unwrap();
    }
}

// Two FIFO queues, using the shared scheduler's HBM operand and kernel cost estimates.
// These counts describe potential overlap only, without device timings or host costs.
#[derive(Default, Debug)]
struct Stats {
    dags: usize,
    pages: usize,
    mme: usize,
    tpc: usize,
    overlap_ns: u64,
    elapsed_ns: u64,
    max_pages: usize,
    index_ns: u64,
    attention_ns: u64,
    gdp_ns: u64,
}

impl Stats {
    fn add(&mut self, nodes: &[Node], reuse: &[Span], files: &[&str]) {
        let first = self.tpc;
        self.dags += 1;
        let pages = Dag::tiled_window_pages(nodes, reuse, STOCK_COMPLETION_DEPTH).unwrap();
        self.pages += pages;
        self.max_pages = self.max_pages.max(pages);
        let mut finish = Vec::new();
        let mut free = [0u64; 2];
        let mut busy = 0;
        for n in nodes {
            let (q, ns) = if matches!(n.op, Operation::Tpc(_)) {
                self.tpc += 1;
                (1, 6000)
            } else {
                self.mme += 1;
                (0, (matrices(&n.op)[1].1 / 2200).max(2000))
            };
            let ready = n.after.iter().map(|&p| finish[p]).max().unwrap_or(0);
            free[q] = free[q].max(ready) + ns;
            finish.push(free[q]);
            busy += ns;
        }
        let elapsed = free[0].max(free[1]);
        self.elapsed_ns += elapsed;
        let overlap = busy - elapsed;
        self.overlap_ns += overlap;
        // Grouping preserves the set of launches in each combined window.
        let has = |prefix| files[first..self.tpc].iter().any(|f| f.starts_with(prefix));
        if has("dsa_idx_") {
            self.index_ns += overlap;
        } else if has("dsa_gather") {
            self.attention_ns += overlap;
        } else if has("gdp_") {
            self.gdp_ns += overlap;
        }
    }
}

pub(super) fn compare(
    mut dags: Vec<PlannedPrefillDag>,
    trace: Trace,
    buffers: &[Span],
    what: &str,
) {
    let files = trace.files.into_inner();
    let mut tpc = trace.views.into_inner().into_iter();
    let mut baseline = Vec::new();
    let (mut listed, mut timed) = (Stats::default(), Stats::default());
    let mut moved = 0;
    let joins = dags.iter().filter(|d| d.first_sram_panel).count();
    PrefillDagOrder::Listed.group(&mut dags).unwrap();
    for d in &dags {
        if !matches!(d.kind, PrefillDagKind::Compute | PrefillDagKind::AttentionWave) {
            continue;
        }
        let wired = Dag::with_tiled_reuse(d.nodes.clone(), buffers, &d.reuse).unwrap();
        let mut original = WaveOrder::Listed.issue(wired, &mut Vec::new()).unwrap();
        listed.add(&original, &d.reuse, &files);
        let base = baseline.len();
        for node in &mut original {
            for p in &mut node.after {
                *p += base;
            }
        }
        baseline.extend(original);
    }
    PrefillDagOrder::Time.group(&mut dags).unwrap();
    let mut base = 0;
    for d in dags {
        if !matches!(d.kind, PrefillDagKind::Compute | PrefillDagKind::AttentionWave) {
            continue;
        }
        let wired = Dag::with_tiled_reuse(d.nodes, buffers, &d.reuse)
            .unwrap_or_else(|e| panic!("{what}: {e:?}"));
        let mut views = Vec::new();
        for (i, node) in wired.iter().enumerate() {
            let original = &baseline[base + i];
            assert!(same(&original.op, &node.op));
            assert!(original
                .after
                .iter()
                .all(|&p| node.after.contains(&(p - base))));
            views.push(operands(&node.op, &mut tpc));
        }
        base += wired.len();
        let issued = WaveOrder::Time.issue(wired.clone(), &mut Vec::new()).unwrap();
        let old = permutation(&wired, &issued);
        moved += old.iter().enumerate().filter(|(i, j)| *i != **j).count();
        check_history(&issued, &old, &views).unwrap_or_else(|e| panic!("{what}: {e}"));
        timed.add(&issued, &d.reuse, &files);
    }
    assert!(tpc.next().is_none());
    assert_eq!(baseline.len(), base);
    assert_eq!((listed.mme, listed.tpc), (timed.mme, timed.tpc));
    assert_eq!(listed.dags, timed.dags + joins);
    assert!(moved > 0, "{what} no movement");
    for s in [&listed, &timed] {
        assert!(s.pages > 0 && s.pages < STOCK_SHARED_PAGES, "{what} {s:?}");
    }
    eprintln!("PREFILL {what} moved={moved} listed={listed:?} timed={timed:?}");
}

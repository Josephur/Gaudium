//! Two narrow products of one input run together, one on each pair of matrix engines.
//!
//! A product of up to 256 columns keeps one engine pair busy. The hyper-connection injection
//! follows the down projection that reads the same row, and the shared expert's gate follows the
//! router: run beside them, 120 products of a one-row step cost no time of their own. The SDK
//! takes such pairs only in programs of single-tile products, so wide products are cut first.
use super::*;
use g2cf_exec::tpc::Operand;

/// Columns of one tile of a wide product.
const TILE: u32 = 4096;
/// Columns a product may have to share the engines with another.
const NARROW: u32 = 256;
/// How many operations back the first product of a pair may be.
const REACH: usize = 8;

type Bytes = (u64, u64);

fn overlap(a: Bytes, b: Bytes) -> bool {
    a.0 < b.0 + b.1 && b.0 < a.0 + a.1
}

/// What an operation a product may move across reads and writes. `None` for the others: a route
/// publisher or a routed train fixes the position of every matrix operation around it.
fn accesses(w: &Work) -> Option<(Vec<Bytes>, Vec<Bytes>)> {
    match w {
        Work::Kernel(p, args, _) if !matches!(p.file, rows::PLAN | rows::PLAN8) && p.spec.operands.len() == args.len() => {
            let (read, written): (Vec<_>, Vec<_>) = args.iter().zip(p.spec.operands).partition(|(_, role)| matches!(role, Operand::Input(_)));
            let spans = |v: Vec<(&Tensor, _)>| v.iter().map(|(t, _)| (t.buffer.address(), t.buffer.bytes())).collect();
            Some((spans(read), spans(written)))
        }
        Work::Matrix(Operation::Gemm(g)) => {
            let [a, b, c] = g.matrix_spans();
            Some((vec![a, b], vec![c]))
        }
        _ => None,
    }
}

/// The columns of a one-row BF16 product, `TILE` at a time. Any other product stays whole.
// TODO(rusty-bends-overhaul): the tiles read the whole input, and their weight columns and
// outputs partition those of the product in order.
fn tiles(g: Gemm) -> Result<Vec<Gemm>> {
    let [m, k, n] = g.dimensions();
    if g.tile_count() == 1 || m != 1 || g.input() != Input::Bf16 || g.b_layout() != BLayout::Kn {
        return Ok(vec![g]);
    }
    let [a, b, c] = g.matrix_spans();
    let [sa, sb, sc] = g.row_strides();
    (0..n)
        .step_by(TILE as usize)
        .map(|at| {
            let (off, wide) = (2 * u64::from(at), TILE.min(n - at));
            let tile = Gemm::bf16(
                m,
                k,
                wide,
                Bf16Matrix::new(a.0, a.1, sa),
                Bf16Matrix::new(b.0 + off, b.1 - off, sb),
                Bf16Matrix::new(c.0 + off, 2 * u64::from(wide), sc.min(wide)),
            )
            .map_err(|e| format!("columns {at}.. of K{k} N{n}: {e:?}"))?;
            if tile.tile_count() != 1 {
                return Err(format!("columns {at}.. of K{k} N{n} take {} tiles", tile.tile_count()).into());
            }
            Ok(tile)
        })
        .collect()
}

fn narrow(g: &Gemm) -> bool {
    let [m, k, n] = g.dimensions();
    m <= 64
        && n <= NARROW
        && g.tile_count() == 1
        && g.input() == Input::Bf16
        && g.b_layout() == BLayout::Kn
        && g.row_strides() == [k, n, n]
        && g.matrix_spans().iter().all(|&(at, _)| at.is_multiple_of(CACHE_LINE))
}

/// The earlier product `g` can run beside.
// TODO(rusty-bends-overhaul): moving `g` up to its partner crosses no route publication, and no
// operation it crosses reads or writes its output or writes what it reads.
fn partner(ops: &[Work], taken: &[ParallelGemm], g: &Gemm) -> Option<usize> {
    if !narrow(g) {
        return None;
    }
    let [a, b, c] = g.matrix_spans();
    for (i, op) in ops.iter().enumerate().rev().take(REACH) {
        let (read, written) = accesses(op)?;
        if written.iter().any(|&s| overlap(s, a) || overlap(s, b) || overlap(s, c)) || read.iter().any(|&s| overlap(s, c)) {
            return None;
        }
        if let Work::Matrix(Operation::Gemm(first)) = op {
            if first.matrix_spans()[0] == a && first.dimensions()[..2] == g.dimensions()[..2] {
                return (narrow(first) && taken.iter().all(|p| p.node != i)).then_some(i);
            }
        }
    }
    None
}

/// Cuts the products lowered since `start`, and gives each one that can share the engines to its
/// partner in `pairs`. A product given away leaves `ops`.
pub(super) fn join(ops: &mut Vec<Work>, pairs: &mut Vec<ParallelGemm>, start: usize) -> Result<()> {
    for op in ops.split_off(start) {
        let Work::Matrix(Operation::Gemm(g)) = op else {
            ops.push(op);
            continue;
        };
        for tile in tiles(g)? {
            match partner(ops, pairs, &tile) {
                Some(node) => pairs.push(ParallelGemm { node, second: tile }),
                None => ops.push(Work::Matrix(Operation::Gemm(tile))),
            }
        }
    }
    Ok(())
}

/// Whether the step of `p` is lowered with pairs: one row, all products BF16. The products of a
/// wider step do not split into tiles with outputs apart, and the SDK pairs BF16 products only.
pub(super) fn pays(p: &RowsPlan) -> bool {
    p.rows == 1 && p.slot_spec.is_none() && !p.prompt_only && p.dense.iter().all(|d| d.shape.operands == "bf16")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The products of a step as (input, weight address, output), one-row tiles of a cut product
    /// joined again.
    fn products(s: &Sequence) -> Vec<(Bytes, u64, Bytes)> {
        let main = s.ops.iter().filter_map(|w| match w {
            Work::Matrix(Operation::Gemm(g)) => Some(g.matrix_spans()),
            _ => None,
        });
        let mut all: Vec<_> = main.chain(s.pairs.iter().map(|p| p.second.matrix_spans())).map(|[a, b, c]| (a, b.0, c)).collect();
        all.sort_by_key(|p| p.2);
        let mut out: Vec<(Bytes, u64, Bytes)> = vec![];
        for (a, b, c) in all {
            match out.last_mut() {
                // (weight columns and output advance together inside one product)
                Some((x, w, y)) if *x == a && y.0 + y.1 == c.0 && *w + y.1 == b => y.1 += c.1,
                _ => out.push((a, b, c)),
            }
        }
        out
    }

    fn lowered(spec: &crate::model_spec::ModelSpec, t: u64, odd: bool, paired: bool) -> (Sequence, usize) {
        let p = RowsPlan::build_replay_ctx(spec, t, 4096).unwrap();
        let [model, scratch, id_lines, routes] = storage(&p).unwrap();
        let b = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd, id_lines, prefill_commit: false };
        let s = if paired { b.lower_paired(routes, p.max_ctx) } else { b.lower(routes) }.unwrap();
        let sections = s.sections(&p).unwrap();
        let in_sections = sections.iter().map(|x| x.pairs.len()).sum();
        assert_eq!(s.pairs.len(), in_sections);
        for x in &sections {
            assert!(x.pairs.iter().all(|p| matches!(x.ops[p.node], Work::Matrix(Operation::Gemm(_)))));
        }
        (s, in_sections)
    }

    #[test]
    fn a_one_row_step_pairs_three_products_a_layer_and_computes_the_same_ones() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for odd in [false, true] {
            let (plain, none) = lowered(&spec, 1, odd, false);
            let (paired, pairs) = lowered(&spec, 1, odd, true);
            assert_eq!((none, pairs), (0, 3 * LAYERS));
            // every product once, over the same bytes
            assert_eq!(products(&plain), products(&paired));
            // one route word less for each product that shares the engines
            assert_eq!(plain.stock, paired.stock + 3 * LAYERS as u32);
            for p in &paired.pairs {
                let Work::Matrix(Operation::Gemm(first)) = &paired.ops[p.node] else { panic!("not a product") };
                assert_eq!(first.matrix_spans()[0], p.second.matrix_spans()[0]);
                assert!(narrow(first) && narrow(&p.second));
            }
            let whole = paired.ops.iter().all(|w| !matches!(w, Work::Matrix(Operation::Gemm(g)) if g.tile_count() != 1));
            assert!(whole, "a wide product stayed whole");
        }
    }

    #[test]
    fn wider_steps_and_fp8_products_stay_as_they_are() {
        let bf16 = crate::engine::qwen4::tests::spec_35b();
        let fp8 = super::super::super::decode::resolved_fp8_spec(true);
        for (spec, t) in [(&bf16, 2), (&bf16, 8), (&fp8, 1)] {
            let ((plain, _), (paired, pairs)) = (lowered(spec, t, false, false), lowered(spec, t, false, true));
            assert_eq!((pairs, plain.ops.len(), plain.stock), (0, paired.ops.len(), paired.stock));
        }
    }

    /// Products over a small arena: A is `k` wide at 0, weights at 1 MiB.
    fn product(a: u64, b: u64, c: u64, n: u32) -> Gemm {
        let at = 0x1001_6000_0000_0000;
        Gemm::bf16(1, 512, n, Bf16Matrix::new(at + a, 1024, 512), Bf16Matrix::new(at + b, 1024 * u64::from(n), n), Bf16Matrix::new(at + c, 2 * u64::from(n), n)).unwrap()
    }

    #[test]
    fn a_product_never_moves_across_a_use_of_its_memory() {
        let work = |g| Work::Matrix(Operation::Gemm(g));
        let first = product(0, 1 << 20, 8192, 256);
        let second = product(0, 2 << 20, 16384, 128);
        let run = |between: Vec<Gemm>| {
            let mut ops: Vec<Work> = [first].into_iter().chain(between).map(work).collect();
            let start = ops.len();
            ops.push(work(second));
            let mut pairs = vec![];
            join(&mut ops, &mut pairs, start).unwrap();
            pairs.first().map(|p| p.node)
        };
        assert_eq!(run(vec![]), Some(0));
        assert_eq!(run(vec![product(4096, 3 << 20, 32768, 256)]), Some(0));
        // reads the output, writes the output, writes the input
        assert_eq!(run(vec![product(16384, 3 << 20, 32768, 256)]), None);
        assert_eq!(run(vec![product(4096, 3 << 20, 16384, 256)]), None);
        assert_eq!(run(vec![product(4096, 3 << 20, 0, 256)]), None);
        // the engines take two products at a time
        let mut ops = vec![work(first), work(second), work(product(0, 3 << 20, 32768, 128))];
        let mut pairs = vec![];
        join(&mut ops, &mut pairs, 1).unwrap();
        assert_eq!((ops.len(), pairs.len()), (2, 1));
    }
}

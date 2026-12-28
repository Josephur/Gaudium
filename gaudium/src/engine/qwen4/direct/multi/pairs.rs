//! Two narrow products of one input run together, one on each pair of matrix engines.
//!
//! A product of up to 256 columns keeps one engine pair busy. The hyper-connection injection
//! follows the down projection that reads the same row: run beside it, 80 products of a one-row
//! step cost no time of their own. The SDK takes such pairs only in programs of single-tile
//! products, so wide products are cut first, and only of BF16 results: the shared expert's gate
//! runs behind the router, whose scores are f32.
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

/// What a kernel or a product reads and writes.
fn operands(w: &Work) -> Option<(Vec<Bytes>, Vec<Bytes>)> {
    match w {
        Work::Kernel(p, args, _) if p.spec.operands.len() == args.len() => {
            let (read, written): (Vec<_>, Vec<_>) = args.iter().zip(p.spec.operands).partition(|(_, role)| matches!(role, Operand::Input(_)));
            let spans = |v: Vec<(&Tensor, _)>| v.iter().map(|(t, _)| (t.buffer.address(), t.buffer.bytes())).collect();
            Some((spans(read), spans(written)))
        }
        Work::Matrix(_) => {
            let [a, b, c] = matrices(w)?;
            Some((vec![a, b], vec![c]))
        }
        _ => None,
    }
}

/// The inputs and the output of a product, rounded or in f32.
fn matrices(w: &Work) -> Option<[Bytes; 3]> {
    match w {
        Work::Matrix(Operation::Gemm(g)) => Some(g.matrix_spans()),
        Work::Matrix(Operation::Fp32(g)) => Some(g.matrix_spans()),
        _ => None,
    }
}

fn publisher(w: &Work) -> bool {
    matches!(w, Work::Kernel(p, ..) if rows::publishes(p.file) || p.file == rows::COPY)
}

/// [`operands`] of an operation a product may move across. `None` for the others: a route
/// publisher or a routed train fixes the position of every matrix operation around it.
fn accesses(w: &Work) -> Option<(Vec<Bytes>, Vec<Bytes>)> {
    (!publisher(w)).then(|| operands(w)).flatten()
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

/// The pairs of the operations `at`, by their place among those.
// TODO(rusty-bends-overhaul): consecutive ranges share out every pair once, each with its node.
pub(super) fn within(pairs: &[ParallelGemm], at: std::ops::Range<usize>) -> Vec<ParallelGemm> {
    pairs.iter().filter(|p| at.contains(&p.node)).map(|p| ParallelGemm { node: p.node - at.start, ..*p }).collect()
}

/// Whether `w` reads or writes what the product over `[a, b, c]` writes, or writes what it reads.
fn meets(w: &Work, [a, b, c]: [Bytes; 3]) -> bool {
    operands(w).is_none_or(|(read, written)| {
        read.iter().any(|&s| overlap(s, c)) || written.iter().any(|&s| [a, b, c].iter().any(|&x| overlap(s, x)))
    })
}

/// Moves the products the next kernel waits for before the others of their run, so that it starts
/// while the engines are still busy with the rest: the route kernel reads the router's product and the
/// shared expert's gate alone, and the shared expert's two products then run beside it.
// TODO(rusty-bends-overhaul): a product crosses only products that neither read nor write what it
// writes nor write what it reads, and no kernel, so every operation reads the bytes it did and the
// route words before every publisher add up to the same offset.
pub(super) fn needed_first(ops: &mut [Work], labels: &mut [String], pairs: &mut [ParallelGemm]) {
    let mut first = 0;
    for next in 0..ops.len() {
        if matrices(&ops[next]).is_some() {
            continue;
        }
        for i in first..next {
            // the products of a place: its own and the one beside it
            let at = |i: usize| {
                matrices(&ops[i]).into_iter().chain(pairs.iter().filter(move |p| p.node == i).map(|p| p.second.matrix_spans()))
            };
            let waits = operands(&ops[next]).is_some() && at(i).any(|g| meets(&ops[next], g));
            let free = (first..i).flat_map(at).all(|x| at(i).all(|g| apart(x, g)));
            if !waits || !free {
                continue;
            }
            ops[first..=i].rotate_right(1);
            labels[first..=i].rotate_right(1);
            for p in pairs.iter_mut().filter(|p| (first..=i).contains(&p.node)) {
                p.node = if p.node == i { first } else { p.node + 1 };
            }
            first += 1;
        }
        first = next + 1;
    }
    pairs.sort_by_key(|p| p.node);
}

/// Whether the last of `ops` is a route publisher that touches nothing of the run of products
/// right before it.
pub(super) fn publishes_beside(ops: &[Work]) -> bool {
    let Some((last, before)) = ops.split_last().filter(|(w, _)| publisher(w)) else {
        return false;
    };
    let mut run = before.iter().rev().take_while(|w| matches!(w, Work::Matrix(_))).peekable();
    run.peek().is_some() && run.all(|w| matches!(w, Work::Matrix(Operation::Gemm(g)) if !meets(last, g.matrix_spans())))
}

/// Whether neither of two products writes what the other reads or writes.
fn apart(x: [Bytes; 3], g: [Bytes; 3]) -> bool {
    !x.iter().any(|&s| overlap(s, g[2])) && !g.iter().any(|&s| overlap(s, x[2]))
}

/// Whether the kernels of `p` run beside products: a verify step, whose scratch is written once.
pub(super) fn overlaps(p: &RowsPlan) -> bool {
    p.rows <= 8 && p.slot_spec.is_none() && !p.prompt_only && !p.striped_indexer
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
        let s = if paired { b.lower_paired(routes, Reach::whole(&p)) } else { b.lower(routes) }.unwrap();
        let sections = s.sections(&p).unwrap();
        let in_sections = sections.iter().map(|x| x.pairs.len()).sum();
        assert_eq!(s.pairs.len(), in_sections);
        for x in &sections {
            assert!(x.pairs.iter().all(|p| matches!(x.ops[p.node], Work::Matrix(Operation::Gemm(_)))));
        }
        (s, in_sections)
    }

    #[test]
    fn a_one_row_step_pairs_two_products_a_layer_and_computes_the_same_ones() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for odd in [false, true] {
            let (plain, none) = lowered(&spec, 1, odd, false);
            let (paired, pairs) = lowered(&spec, 1, odd, true);
            assert_eq!((none, pairs), (0, 2 * LAYERS));
            // every product once, over the same bytes
            assert_eq!(products(&plain), products(&paired));
            // one route word less for each product that shares the engines
            assert_eq!(plain.stock, paired.stock + 2 * LAYERS as u32);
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

    #[test]
    fn the_narrow_rows_of_a_step_have_one_place_on_the_chip() {
        use g2cf_exec::arena::SRAM_BYTES;
        let bf16 = crate::engine::qwen4::tests::spec_35b();
        let fp8 = super::super::super::decode::resolved_fp8_spec(true);
        let chip = Arena::sram(SRAM_BYTES).unwrap().backing();
        for (spec, t, ctx) in [(&bf16, 1, 4096), (&bf16, 1, 262_144), (&bf16, 1, 1 << 20), (&bf16, 2, 32_768), (&fp8, 1, 4096), (&fp8, 2, 4096)] {
            let p = RowsPlan::build_replay_ctx(spec, t, ctx).unwrap();
            let [model, scratch, id_lines, routes] = storage(&p).unwrap();
            assert!((1..=SRAM_BYTES).contains(&p.chip_bytes()), "{} bytes", p.chip_bytes());
            let (hbm, near) = (p.bind(model, scratch).unwrap(), p.bind_on_chip(model, scratch, Some(chip)).unwrap());
            // a tensor moves whole, and two that share bytes keep their distance
            let mut moved = vec![];
            for name in p.scratch_names() {
                let (a, b) = (hbm.tensor(name, false).unwrap(), near.tensor(name, false).unwrap());
                assert_eq!((a.bytes(), b), (b.bytes(), near.tensor(name, true).unwrap()), "{name}");
                if a != b {
                    assert!(chip.contains(b), "{name}");
                    moved.push((a, b));
                }
            }
            moved.sort_by_key(|(a, _)| a.address());
            for w in moved.windows(2) {
                let ((a, b), (c, d)) = (w[0], w[1]);
                assert_eq!(a.overlaps(c), b.overlaps(d));
                assert!(!a.overlaps(c) || c.address() - a.address() == d.address() - b.address());
            }
            // only gathered caches stay behind, and what the matrix engines need in HBM at FP8
            let stay = |n: &&str| hbm.tensor(n, false).unwrap() == near.tensor(n, false).unwrap();
            if spec.fp8_weights == bf16.fp8_weights {
                // (and the index scores of the longest context)
                let large = |n: &str| n.ends_with("_kg") || n.ends_with("_vg") || ctx > 262_144 && (n.ends_with("_isc") || n.ends_with("_iss"));
                assert!(p.scratch_names().filter(stay).all(large), "{ctx}");
            }
            assert!((0..LAYERS).all(|l| !stay(&format!("L{l}_ahc_xn").as_str())));
            // and every kernel and product takes its operands there
            let b = Bound { p: &p, b: near, odd: false, id_lines, prefill_commit: false };
            let s = b.lower_paired(routes, Reach::whole(&p)).unwrap();
            let plain = Bound { b: hbm, ..b }.lower_paired(routes, Reach::whole(&p)).unwrap();
            assert_eq!((s.ops.len(), s.stock, &s.published, s.pairs.len(), &s.labels), (plain.ops.len(), plain.stock, &plain.published, plain.pairs.len(), &plain.labels));
        }
        // two rows with the scores of a long context do not fit, and wider steps stay in HBM
        for (t, ctx) in [(2, 262_144), (4, 4096), (8, 4096), (32, 4096)] {
            assert_eq!(RowsPlan::build_replay_ctx(&bf16, t, ctx).unwrap().chip_bytes(), 0, "{t} rows at {ctx}");
        }
    }

    /// Products over a small arena: A is `k` wide at 0, weights at 1 MiB.
    fn product(a: u64, b: u64, c: u64, n: u32) -> Gemm {
        let at = 0x1001_6000_0000_0000;
        Gemm::bf16(1, 512, n, Bf16Matrix::new(at + a, 1024, 512), Bf16Matrix::new(at + b, 1024 * u64::from(n), n), Bf16Matrix::new(at + c, 2 * u64::from(n), n)).unwrap()
    }

    #[test]
    fn a_kernel_starts_beside_the_products_it_does_not_read() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for t in [1, 2, 8] {
            let p = RowsPlan::build_replay_ctx(&spec, t, 4096).unwrap();
            let [model, scratch, id_lines, routes] = storage(&p).unwrap();
            let b = Bound { p: &p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: false };
            let (plain, s) = (b.lower(routes).unwrap(), b.lower_paired(routes, Reach::whole(&p)).unwrap());
            assert!(!plain.beside && s.beside);
            assert_eq!(plain.published.len(), s.published.len());
            // the attention's f32 products stay where they are, in the same order
            let attention = |s: &Sequence| -> Vec<(String, usize)> {
                let mut kernels = 0;
                let mut out = vec![];
                for (w, l) in s.ops.iter().zip(&s.labels) {
                    kernels += usize::from(matches!(w, Work::Kernel(..)));
                    if matches!(w, Work::Matrix(Operation::Fp32(_))) && !l.contains("rlogit") {
                        out.push((l.clone(), kernels));
                    }
                }
                out
            };
            assert!(!attention(&s).is_empty() && attention(&plain) == attention(&s));
            if t > 1 {
                assert_eq!((plain.stock, &plain.published), (s.stock, &s.published));
            }
            for section in s.sections(&p).unwrap() {
                let (after, at) = (section.controls(), |l: &str| section.labels.iter().position(|x| x == l).unwrap());
                for l in 0..LAYERS {
                    let [router, shared, gate, up, route, down, plan] =
                        ["rlogit_gemm", "sgl_gemm", "gate_gemm", "up_gemm", "route", "mo_gemm", "mw_0_plan"].map(|n| at(&format!("L{l}_{n}")));
                    assert!(router < shared && shared < gate && gate < up && up < route && down < plan);
                    // the publisher follows the kernel before the product, not the product
                    assert_eq!(after[plan], [down - 1]);
                }
            }
        }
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

//! Separate BF16 QKV and Z projections.
//! The two [N,K] slices are original checkpoint rows, with no repack.
//! Their dense [T,N] outputs partition the old temporary by bytes. No
//! external reader may observe that changed logical row layout.
use super::*;

const HIDDEN: u32 = 5120;
const QKV: u32 = 10240;
const Z: u32 = 6144;
const TOTAL: u32 = QKV + Z;

#[derive(Default)]
pub(super) struct Bindings {
    pub(super) ids: BTreeSet<usize>,
}

impl Bindings {
    /// The split of the projections of these sizes, or none for a model of other sizes.
    // TODO(rusty-bends-overhaul): only the two named consumers may read a split projection.
    pub(super) fn checked(
        nodes: &[NodeIoView<'_>],
        t: u32,
        uses: &BTreeMap<usize, usize>,
        geom: &Geometry,
    ) -> Result<Self> {
        let mut plan = Self::default();
        let recurrent = geom.recurrent().count();
        let sizes = (geom.hidden, geom.recurrent_widths()) == (HIDDEN.into(), [QKV.into(), Z.into()]);
        if !sizes || !matches!(t, 1 | 8 | 16 | 64 | 128 | 256) {
            return Ok(plan);
        }
        let mut seen = BTreeSet::new();
        let mut quant = 0;
        for (i, projection) in nodes.iter().enumerate() {
            let Some(layer) = projection.name.strip_suffix("_qkvz_gemm") else {
                continue;
            };
            let idx: u32 = layer.strip_prefix('L').ok_or("bad QKVZ layer")?.parse()?;
            if !seen.insert(idx) {
                return Err("duplicate QKVZ layer".into());
            }
            if projection.guid == "fp8_gemm_bf16" {
                quant += 1;
                continue;
            }
            let [output] = projection.outputs.as_slice() else {
                return Err("QKVZ arity".into());
            };
            let take = |offset: usize, name: &str, guid: &str, input: usize| {
                nodes.get(i + offset).is_some_and(|n| {
                    n.name == format!("{layer}_{name}")
                        && n.guid == guid
                        && n.inputs
                            .get(input)
                            .is_some_and(|v| v.id == output.id && v.dims == output.dims)
                })
            };
            if projection.guid != "gemm"
                || output.dims != [u64::from(TOTAL), u64::from(t)]
                || output.bytes != 2 * u64::from(TOTAL) * u64::from(t)
                || uses.get(&output.id) != Some(&2)
                || !(if t == 1 {
                    take(2, "gdn", direct_gdn::graph::GDN_ONE, 0) && take(2, "gdn", direct_gdn::graph::GDN_ONE, 7)
                } else {
                    take(2, "gdn_prep", "gaudium_gdn_prep", 0) && take(if u64::from(t) >= direct_gdn::WIDE { 6 } else { 5 }, "gdn_post", "gaudium_gdn_post", 1)
                })
                || !plan.ids.insert(output.id)
            {
                return Err(format!("unexpected QKVZ partition at {}", projection.name).into());
            }
        }
        if seen.len() != recurrent || (quant != recurrent && plan.ids.len() != recurrent) {
            return Err(format!("expected all {recurrent} target QKVZ projections in one precision").into());
        }
        Ok(plan)
    }

    pub(super) fn view(&self, n: &NodeIoView<'_>, args: &mut [Arg<'_>], t: u32) -> Result<()> {
        if self.ids.is_empty() {
            return Ok(());
        }
        for (i, v) in n.inputs.iter().enumerate() {
            if !self.ids.contains(&v.id) {
                continue;
            }
            let z = match (n.guid, i) {
                ("gaudium_gdn_prep", 0) => false,
                ("gaudium_gdn_post", 1) => true,
                (direct_gdn::graph::GDN_ONE, 0 | 7) => i == 7,
                _ => return Err("unexpected QKVZ read".into()),
            };
            let arg = args.get_mut(i).ok_or("missing QKVZ argument")?;
            if arg.elem != Operand::Input(Element::Bf16)
                || arg.dims != [TOTAL, t]
                || arg.name != v.name
            {
                return Err("unexpected QKVZ operand".into());
            }
            arg.span = split_span(arg.span, t, z)?;
            arg.dims[0] = if z { Z } else { QKV };
        }
        Ok(())
    }
}

// TODO(rusty-bends-overhaul): dense QKV and Z subspans partition the old scratch without padding.
fn split_span(s: Span, rows: u32, z: bool) -> Result<Span> {
    let row_bytes = 2 * u64::from(rows);
    if s.bytes() != row_bytes * u64::from(TOTAL) || !s.address().is_multiple_of(128) {
        return Err("incorrect aligned projection extent".into());
    }
    let offset = if z { row_bytes * u64::from(QKV) } else { 0 };
    let bytes = row_bytes * u64::from(if z { Z } else { QKV });
    Ok(s.subspan(offset, bytes)?)
}

// Repeated N for short rows, regular and tall descriptors for prefill.
fn tiles(m: u32, n: u32) -> u32 {
    match m {
        1 | 8 | 16 => 1,
        64 => n / 1024,
        128 | 256 => n / 512,
        _ => 0,
    }
}
#[cfg(test)]
fn project(d: Dense, spans: [Span; 3]) -> Result<Vec<Operation>> {
    project_at(d, spans, false)
}

fn issued(m: u32, n: u32, local: bool) -> u32 {
    if local {
        n.div_ceil(8192)
    } else {
        tiles(m, n)
    }
}

pub(super) fn project_at(d: Dense, [a, b, c]: [Span; 3], local: bool) -> Result<Vec<Operation>> {
    if d.kind != Format::Bf16
        || d.k != HIDDEN
        || d.n != TOTAL
        || d.batches != 1
        || !matches!(d.m, 1 | 8 | 16 | 64 | 128 | 256)
    {
        return Err("invalid projection group".into());
    }
    let input = if local { Input::Sram } else { Input::Hbm };
    // Validate the whole original extent and aliases first.
    let original = d.for_location([a, b, c], super::super::product::ALL, input)?;
    let [Operation::Gemm(g)] = original.as_slice() else {
        return Err("invalid projection tiles".into());
    };
    if g.tile_count() != issued(d.m, d.n, local) {
        return Err("unexpected original descriptor geometry".into());
    }
    let mut parts = Vec::with_capacity(2);
    for (z, width) in [(false, QKV), (true, Z)] {
        let s = Dense { n: width, ..d };
        let mut ops = s.for_location(
            [a, split_span(b, d.k, z)?, split_span(c, d.m, z)?],
            super::super::product::ALL,
            input,
        )?;
        let [Operation::Gemm(p)] = ops.as_slice() else {
            return Err("unexpected split product".into());
        };
        if p.tile_count() != issued(d.m, width, local) {
            return Err("unexpected split descriptor geometry".into());
        }
        parts.append(&mut ops);
    }
    Ok(parts)
}

// After permutation the local nodes are BA, QKV, Z, gate, prep, the calls of the recurrence, post.
// All parents are earlier indices. Restricting this walk to those nodes is exact for local
// reachability, even when dependencies cross layers.
pub(super) fn validate_edges(nodes: &[Node], start: usize, calls: usize) -> Result<()> {
    let seq = nodes.get(start..start + 6 + calls).ok_or("short GDN sequence")?;
    check_local(start, calls, |i| seq[i].after.as_slice())
}

fn check_local<'a>(start: usize, calls: usize, get: impl Fn(usize) -> &'a [usize]) -> Result<()> {
    let post = 5 + calls;
    if calls == 0 || post >= 64 {
        return Err(format!("a recurrence of {calls} calls").into());
    }
    let mut ancestors = vec![0u64; post + 1];
    for i in 0..=post {
        for &parent in get(i) {
            if parent >= start + i {
                return Err("non-topological split edge".into());
            }
            if parent >= start {
                let k = parent - start;
                ancestors[i] |= ancestors[k] | (1 << k);
            }
        }
    }
    let has = |a: usize, b: usize| ancestors[b] & (1 << a) != 0;
    // (the last call of the recurrence writes its rows)
    let last = post - 1;
    if !has(0, 3)
        || !has(1, 4)
        || !has(3, last)
        || !has(4, last)
        || !has(last, post)
        || !has(2, post)
        || (3..post).any(|i| has(2, i))
    {
        return Err(format!("unexpected split reachability {ancestors:?}").into());
    }
    Ok(())
}

/// The recurrent layers of a one-row step in `section`: each launch behind the products of the two parts of its projection
/// and the one of its gates, with exactly their results, which lie side by side.
#[cfg(test)]
fn audit_row(section: &Section, lib: &Library) -> usize {
    let products: Vec<_> = section.calls.iter().enumerate().filter_map(|(i, c)| if let Call::Project(Operation::Gemm(g)) = c { Some((i, g.dimensions(), g.matrix_spans())) } else { None }).collect();
    let mut count = 0;
    for (at, call) in section.calls.iter().enumerate() {
        let Call::Kernel(slot, args) = call else { continue };
        let file = lib.texts.programs[*slot].file;
        if !file.starts_with("gdn_one") {
            continue;
        }
        // (with both sides of the convolution rows in one operand there is one less in front)
        let own = usize::from(!file.starts_with("gdn_ones"));
        let of = |arg: &Tensor| (arg.buffer.address(), arg.buffer.bytes());
        if of(&args[0]) == of(&args[6 + own]) {
            continue; // (one product has made the whole projection)
        }
        let [q, z, ba] = [(&args[0], QKV), (&args[6 + own], Z), (&args[3 + own], 128)].map(|(arg, n)| {
            let (i, dims, [a, b, _]) = products.iter().rfind(|(i, _, [_, _, c])| *i < at && *c == of(arg)).expect("no product in front");
            assert_eq!((*dims, arg.size[0]), ([1, HIDDEN, n], n));
            (*i, *a, *b, of(arg))
        });
        assert!(q.1 == z.1 && q.1 == ba.1 && q.2 .0 + q.2 .1 == z.2 .0 && q.3 .0 + q.3 .1 == z.3 .0, "the two parts of a projection");
        count += 1;
    }
    count
}


#[cfg(test)]
pub(super) fn audit(
    section: &Section,
    lib: &Library,
    t: u32,
    local: bool,
) -> Result<usize> {
    use Operand::{Input, Output};
    if t == 1 {
        return Ok(audit_row(section, lib));
    }
    let order = section.order.inverse(section.len())?;
    let mut count = 0;
    for (start, pat) in &section.order.runs {
        let start = *start;
        let Some(calls) = section.order.split else {
            continue;
        };
        let base = start + pat.len() - 5;
        let post = 5 + calls;
        let recurrence = 5..post;
        let mut reads = vec![Vec::new(); post + 1];
        let mut writes = vec![Vec::new(); post + 1];
        let mut after = vec![Vec::new(); post + 1];
        // Recover real address ranges from the emitted arguments. Do not
        // depend on the host graph's original combined tensor IDs.
        for old in start..=base + post {
            if order[old] < base {
                continue;
            }
            let i = order[old] - base;
            match &section.calls[old] {
                Call::Project(Operation::Gemm(g)) => {
                    let [a, b, c] = g.matrix_spans();
                    if i == 1 || i == 2 {
                        let n = if i == 1 { QKV } else { Z };
                        assert_eq!(g.dimensions(), [t, HIDDEN, n]);
                        assert_eq!(g.tile_count(), issued(t, n, local));
                        assert_eq!(c.1, u64::from(t * n) * 2);
                        assert_eq!(b.1, u64::from(HIDDEN * n) * 2);
                    }
                    reads[i].extend([a, b]);
                    writes[i].push(c);
                }
                Call::Project(Operation::DenseF32(g)) if recurrence.contains(&i) => {
                    let [a, b, c] = g.matrix_spans();
                    reads[i].extend([a, b]);
                    writes[i].push(c);
                }
                Call::Expert(slot, args, _) if recurrence.contains(&i) => {
                    for (t, op) in args.iter().zip(lib.texts.pinned[*slot].0.spec.operands) {
                        let range = (t.buffer.address(), t.buffer.bytes());
                        match op {
                            Input(_) => reads[i].push(range),
                            Output(_) => writes[i].push(range),
                        }
                    }
                }
                Call::Kernel(slot, args) => {
                    let prog = lib.texts.programs[*slot];
                    assert_eq!(args.len(), prog.sig.ops.len());
                    if i == 4 || i == post {
                        let (file, which, dim) = if i == 4 {
                            // (a whole step has both sides of the kept rows in one operand)
                            let file = match args.len() {
                                _ if u64::from(t) >= direct_gdn::WIDE => "direct_prompt_prepa_gaudi2.o",
                                7 => "gdn_prepgs_gaudi2.o",
                                _ => "gdn_prepg_gaudi2.o",
                            };
                            (file, 0, QKV)
                        } else {
                            (
                                if t >= 64 {
                                    "gdn_post_widez_gaudi2.o"
                                } else {
                                    "gdn_postdz_gaudi2.o"
                                },
                                1,
                                Z,
                            )
                        };
                        assert_eq!(prog.file, file);
                        assert_eq!(args[which].size, [dim, t, 1, 1, 1]);
                        assert_eq!(args[which].stride[0], 1);
                        assert_eq!(args[which].stride[1], if t == 1 { 0 } else { dim });
                    }
                    for (t, op) in args.iter().zip(prog.sig.ops) {
                        let range = (t.buffer.address(), t.buffer.bytes());
                        match op {
                            Input(_) => reads[i].push(range),
                            Output(_) => writes[i].push(range),
                        }
                    }
                }
                _ => panic!("unrecognized local split call"),
            }
        }
        assert_eq!(reads[1][0], reads[2][0]);
        let consecutive = |(x, n): (u64, u64), (y, _): (u64, u64)| assert_eq!(x + n, y);
        if start != base {
            let mut out = Vec::new();
            for idx in start..=base {
                let old = order.iter().position(|&x| x == idx).unwrap();
                let Call::Project(Operation::Gemm(g)) = &section.calls[old] else {
                    panic!("missing BA")
                };
                assert_eq!(g.dimensions(), [64, HIDDEN, 128]);
                let [a, b, c] = g.matrix_spans();
                if idx < base {
                    reads[0].extend([a, b]);
                } else {
                    assert_eq!(writes[0], [c]);
                }
                out.push(c);
            }
            assert_eq!(out.len(), (t / 64) as usize);
            for a in out.windows(2) {
                consecutive(a[0], a[1]);
            }
            let region = (out[0].0, out.iter().map(|v| v.1).sum::<u64>());
            assert_eq!(region, reads[3][0]);
            assert_eq!(region.1, u64::from(t) * 128 * 2);
            writes[0][0] = region;
        }
        consecutive(reads[1][1], reads[2][1]);
        consecutive(writes[1][0], writes[2][0]);
        assert_eq!(reads[4][0], writes[1][0]);
        assert_eq!(reads[post][1], writes[2][0]);
        for &(p, j) in &section.edges {
            if (start..=base + post).contains(&j) && order[j] >= base {
                after[order[j] - base].push(order[p]);
            }
        }
        for i in 0..=post {
            for j in 0..i {
                for &(x, n) in &writes[j] {
                    for &(y, b) in &writes[i] {
                        assert!(x + n <= y || y + b <= x);
                    }
                    for &(y, b) in &reads[i] {
                        if x + n > y && y + b > x {
                            // (the calls of a recurrence take chunks of a stack)
                            assert!((x, n) == (y, b) || recurrence.contains(&i) || recurrence.contains(&j));
                            after[i].push(base + j);
                        }
                    }
                }
                for &(x, n) in &reads[j] {
                    for &(y, b) in &writes[i] {
                        assert!(x + n <= y || y + b <= x);
                    }
                }
            }
        }
        check_local(base, calls, |i| &after[i])?;
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn missing_parent_and_accidental_stall_are_rejected() {
        let adj = [
            vec![],
            vec![],
            vec![],
            vec![0],
            vec![1],
            vec![3, 4],
            vec![5, 2],
        ];
        assert!(check_local(0, 1, |i| &adj[i]).is_ok());
        for &(to, from) in &[(3, 0), (4, 1), (5, 3), (5, 4), (6, 5), (6, 2)] {
            let mut bad = adj.clone();
            bad[to].retain(|x| *x != from);
            assert!(check_local(0, 1, |i| &bad[i]).is_err());
        }
        for to in [1, 3, 4, 5] {
            let mut stalled = adj.clone();
            stalled[to].push(2);
            assert!(check_local(0, 1, |i| &stalled[i]).is_err());
        }
    }

    #[test]
    fn halves_share_only_input_and_reject_truncated_or_aliased_extents() {
        let slab = Arena::hbm(0x1001_6000_8000_0000, 256 << 20)
            .unwrap()
            .backing();
        for m in [1, 8, 16, 64, 128, 256] {
            let dense = Dense {
                kind: Format::Bf16,
                m,
                k: HIDDEN,
                n: TOTAL,
                batches: 1,
            };
            let a = slab.subspan(0, 2 * u64::from(HIDDEN * m)).unwrap();
            let b = slab
                .subspan(4 << 20, 2 * u64::from(HIDDEN * TOTAL))
                .unwrap();
            let c = slab.subspan(200 << 20, 2 * u64::from(TOTAL * m)).unwrap();
            let parts = project(dense, [a, b, c]).unwrap();
            assert_eq!(parts.len(), 2);
            for (s, rows) in [(b, HIDDEN), (c, m)] {
                let l = split_span(s, rows, false).unwrap();
                let r = split_span(s, rows, true).unwrap();
                assert_eq!(l.address(), s.address());
                assert_eq!(l.address() + l.bytes(), r.address());
                assert_eq!(s.bytes(), l.bytes() + r.bytes());
                assert!(!l.overlaps(r));
                assert!(split_span(s.subspan(0, s.bytes() - 128).unwrap(), rows, false).is_err());
                assert!(split_span(s.subspan(0, s.bytes() - 128).unwrap(), rows, true).is_err());
            }
            assert!(project(dense, [a, b, b.subspan(0, c.bytes()).unwrap()]).is_err());
            assert!(project(dense, [a, b, c.subspan(0, c.bytes() - 128).unwrap()]).is_err());
            assert!(project(
                Dense {
                    kind: Format::Quant,
                    ..dense
                },
                [a, b, c]
            )
            .is_err());
        }
    }
}

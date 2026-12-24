//! Kernel launches of a decode step that one launch can do.
//!
//! A step is one serial chain of small launches, and on one row most of them take longer to start
//! and to drain than to compute. The merged builds of the kernels do a launch and the ones that
//! feed it, with the same arithmetic (`sim_check ik_merged` compares them byte for byte):
//!
//! | launches | merged |
//! |---|---|
//! | mix, norm | `ik_mixn`, `ik_mixfn` |
//! | message gate, norm | `ik_mgatefn` |
//! | save of the attention rows, their convolution | `ik_convas` |
//! | weighted sum of the experts, save, convolution | `ik_convms` |
//! | save of the key rows, save of the value rows, K/V preparation | `ik_kvpreps` |
//! | expert selection, dispatch plan (one row) | `ik_route_rp` |
//!
//! A merged launch takes the place of the last of its launches. A launch is moved there only if
//! nothing between reads what it writes or writes what it touches, and a tensor disappears only
//! if the graph alone knows it and the next launch is its one reader.

use super::kernels::{self, Call, K};
use super::lower::{Lowered, Op, Operand, Work};

/// The writer and the readers (operand uses) of every buffer.
struct Uses {
    writers: Vec<Vec<usize>>,
    readers: Vec<Vec<usize>>,
}

impl Uses {
    fn of(l: &Lowered) -> Self {
        let mut u = Uses { writers: vec![Vec::new(); l.buffers.len()], readers: vec![Vec::new(); l.buffers.len()] };
        for (i, op) in l.ops.iter().enumerate() {
            op.inputs.iter().for_each(|v| u.readers[v.buffer].push(i));
            op.outputs.iter().for_each(|v| u.writers[v.buffer].push(i));
        }
        u
    }

    /// The one launch of kernel `k` that writes all of what operand `v` reads.
    fn maker<'a>(&self, l: &'a Lowered, v: &Operand, k: &[K]) -> Option<(usize, &'a Op, &'a Call)> {
        let [i] = self.writers[v.buffer][..] else { return None };
        let op = &l.ops[i];
        match &op.work {
            Work::Tpc(c) if k.contains(&c.kernel) && op.outputs.iter().any(|o| o.buffer == v.buffer && o.bytes == v.bytes) => Some((i, op, c)),
            _ => None,
        }
    }
}

/// One merge: the launches it replaces before the last one, and the launch that takes its place.
type Merge = (Vec<usize>, Op);

/// The merge that ends with operation `j`, if its kernel has one and the launches before it match.
fn merge(l: &Lowered, u: &Uses, private: &dyn Fn(&str) -> bool, j: usize) -> Option<Merge> {
    let last = &l.ops[j];
    let Work::Tpc(call) = &last.work else { return None };
    // A tensor that is gone after the merge: only this graph knows it, only `j` reads it.
    let gone = |v: &Operand, reader: usize| private(&l.buffers[v.buffer].name) && u.readers[v.buffer] == [reader];
    let op = |kernel: K, scalars: Vec<u32>, inputs: Vec<Operand>, outputs: Vec<Operand>| Op {
        node: last.node.clone(),
        work: Work::Tpc(Call { kernel, scalars, space: call.space }),
        inputs,
        outputs,
    };
    // The save that fills `ring`, at the position the launch that reads the ring uses (its rows may
    // be wider than the ring: both launches take the ring's channels).
    let save = |ring: &Operand, cursor: &Operand, coff: u32| {
        let (i, s, c) = u.maker(l, ring, &[K::Save])?;
        (s.outputs[0] == *ring && s.inputs[1] == *cursor && c.scalars == [coff]).then_some((i, s.inputs[0].clone(), ring.clone()))
    };
    match call.kernel {
        K::Norm => {
            let row = &last.inputs[0];
            let (i, m, c) = u.maker(l, row, &[K::Mix, K::MixF, K::MGateF])?;
            // One query: the norm reads the whole row, and the row is what was written.
            let whole = |v: &Operand| v.dims.iter().skip(2).all(|&d| d == 1);
            if !whole(row) || !whole(&m.outputs[0]) || m.outputs[0].dims[..2] != row.dims[..2] || call.scalars[0] != 0 || !gone(row, j) {
                return None;
            }
            let mut inputs = m.inputs.clone();
            inputs.push(last.inputs[1].clone());
            let kernel = match c.kernel {
                K::MixF => K::MixFN,
                K::Mix => K::MixN,
                _ => K::MGateFN,
            };
            Some((vec![i], op(kernel, vec![c.scalars[0], c.scalars[1], call.scalars[1]], inputs, last.outputs.clone())))
        }
        K::ConvA => {
            let [ring, cw, xin, ctl, cursor] = &last.inputs[..] else { return None };
            let (i, x, ring) = save(ring, cursor, call.scalars[0])?;
            let inputs = vec![x, cw.clone(), xin.clone(), ctl.clone(), cursor.clone()];
            Some((vec![i], op(K::ConvAS, call.scalars.clone(), inputs, vec![ring, last.outputs[0].clone()])))
        }
        K::ConvM => {
            let [ring, cw, res, cursor] = &last.inputs[..] else { return None };
            let (i, x, ring) = save(ring, cursor, call.scalars[0])?;
            let (k, comb, c) = u.maker(l, &x, &[K::W4Comb])?;
            if !gone(&x, i) || comb.outputs[0].dims != x.dims || x.dims[0] != ring.dims[0] {
                return None;
            }
            let mut inputs = comb.inputs.clone();
            inputs.extend([cw.clone(), res.clone(), cursor.clone()]);
            let mut scalars = call.scalars.clone();
            scalars.push(c.scalars[0]);
            Some((vec![k, i], op(K::ConvMS, scalars, inputs, vec![ring, last.outputs[0].clone()])))
        }
        K::KvPrep => {
            let [kraw, vraw, kx, vx, kcw, vcw, cursor] = &last.inputs[..] else { return None };
            let (i, k, kring) = save(kraw, cursor, call.scalars[1])?;
            let (n, v, vring) = save(vraw, cursor, call.scalars[1])?;
            // The rows it takes its own coefficients from are the rows it saves.
            if (k.buffer, v.buffer) != (kx.buffer, vx.buffer) || k.dims != kx.dims || v.dims != vx.dims {
                return None;
            }
            let inputs = vec![k, v, kcw.clone(), vcw.clone(), cursor.clone()];
            let outputs = vec![kring, vring, last.outputs[0].clone(), last.outputs[1].clone()];
            Some((vec![i, n], op(K::KvPrepS, call.scalars.clone(), inputs, outputs)))
        }
        K::Plan => {
            let ids = &last.inputs[0];
            let (i, r, c) = u.maker(l, ids, &[K::RouteR])?;
            if ids.dims.get(1).copied().unwrap_or(1) != 1 || r.outputs[0].dims != ids.dims || !gone(ids, j) || c.scalars[0] != call.scalars[0] {
                return None;
            }
            Some((vec![i], op(K::RouteRP, c.scalars.clone(), r.inputs.clone(), vec![last.outputs[0].clone(), r.outputs[1].clone()])))
        }
        _ => None,
    }
}

/// Whether every operation of `from` may run where `j` does: nothing between touches what it
/// writes or writes what it reads, by data or by a control edge.
fn movable(l: &Lowered, from: &[usize], j: usize) -> bool {
    from.iter().all(|&i| {
        i < j
            && (i + 1..j).filter(|k| !from.contains(k)).all(|k| {
                let (a, b) = (&l.ops[i], &l.ops[k]);
                let meets = |x: &[Operand], y: &[Operand]| x.iter().any(|v| y.iter().any(|w| v.buffer == w.buffer));
                !meets(&a.outputs, &b.inputs) && !meets(&a.outputs, &b.outputs) && !meets(&a.inputs, &b.outputs) && !l.control.contains(&(i, k))
            })
    })
}

/// Merges the launches of `l` the merged builds cover. `private` names the tensors only this
/// graph touches; those no operation touches afterwards leave the buffer list.
// TODO(rusty-bends-overhaul): every tensor still named holds after the merged graph what it holds
// after `l`, and every launch replaced is in exactly one merge.
pub(crate) fn fuse(l: &mut Lowered, private: &dyn Fn(&str) -> bool) -> Result<(), String> {
    if !l.shared.is_empty() {
        return Err("launches merge before shared runs are marked".into());
    }
    let u = Uses::of(l);
    // Where every operation goes: itself, or the operation that takes its place.
    let mut into: Vec<usize> = (0..l.ops.len()).collect();
    let mut placed: Vec<(usize, Op)> = Vec::new();
    for j in 0..l.ops.len() {
        if let Some((from, op)) = merge(l, &u, private, j).filter(|(from, _)| movable(l, from, j)) {
            if from.iter().any(|&i| into[i] != i) {
                return Err(format!("{}: a launch would merge twice", op.node));
            }
            from.iter().for_each(|&i| into[i] = j);
            placed.push((j, op));
        }
    }
    for (j, op) in placed {
        let kinds = op.inputs.iter().map(|v| kernels::element(v.dtype).map(g2cf_exec::tpc::Operand::Input));
        let kinds = kinds.chain(op.outputs.iter().map(|v| kernels::element(v.dtype).map(g2cf_exec::tpc::Operand::Output)));
        let Work::Tpc(c) = &op.work else { unreachable!("a merge is a kernel launch") };
        if kinds.collect::<Result<Vec<_>, _>>()? != kernels::operands(c.kernel) {
            return Err(format!("{}: operands do not match {}", op.node, kernels::DEFS[c.kernel as usize].file));
        }
        l.ops[j] = op;
    }
    let mut new = vec![0; l.ops.len()];
    let mut n = 0;
    for i in 0..l.ops.len() {
        new[i] = n;
        n += usize::from(into[i] == i);
    }
    let mut i = 0;
    l.ops.retain(|_| {
        i += 1;
        into[i - 1] == i - 1
    });
    for (a, b) in &mut l.control {
        (*a, *b) = (new[into[*a]], new[into[*b]]);
    }
    l.control.retain(|(a, b)| a != b);
    if l.control.iter().any(|(a, b)| a > b) {
        return Err("a merge reverses a control edge".into());
    }
    drop_unused(l, private);
    Ok(())
}

/// Removes the private buffers no operation touches.
fn drop_unused(l: &mut Lowered, private: &dyn Fn(&str) -> bool) {
    let mut keep: Vec<bool> = l.buffers.iter().map(|b| !private(&b.name)).collect();
    for v in l.ops.iter().flat_map(|o| o.inputs.iter().chain(&o.outputs)) {
        keep[v.buffer] = true;
    }
    let mut at = Vec::with_capacity(keep.len());
    let mut n = 0;
    for &k in &keep {
        at.push(n);
        n += usize::from(k);
    }
    for v in l.ops.iter_mut().flat_map(|o| o.inputs.iter_mut().chain(&mut o.outputs)) {
        v.buffer = at[v.buffer];
    }
    let mut i = 0;
    l.buffers.retain(|_| {
        i += 1;
        keep[i - 1]
    });
}

#[cfg(test)]
mod tests {
    use super::super::{lower, plan};
    use super::*;
    use crate::engine::inkling2::{packer::IkExpertFmt, tests::mini, try_build_step_graph, IkDims, IK_CHUNK};
    use std::collections::{BTreeMap, BTreeSet};

    fn step(nch: u64) -> (Lowered, IkDims) {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        let d = IkDims::from_spec(&mini(), 1).unwrap().with_routed(true, fmts);
        (lower::lower(&try_build_step_graph(&d, nch * IK_CHUNK, nch, 1, &[]).unwrap()).unwrap(), d)
    }

    fn count(l: &Lowered) -> BTreeMap<K, usize> {
        let mut m = BTreeMap::new();
        for op in &l.ops {
            if let Work::Tpc(c) = &op.work {
                *m.entry(c.kernel).or_insert(0) += 1;
            }
        }
        m
    }

    /// Every application merges all of its small launches; what the step leaves behind (rings,
    /// caches, readout) is still written, once, and every read still follows its write.
    #[test]
    fn every_application_of_the_step_merges() {
        for nch in [1, 4] {
            let (plain, d) = step(nch);
            let apps = d.n_apps;
            let mut l = plain.clone();
            fuse(&mut l, &plan::prompt_scratch).unwrap();
            let (a, b) = (count(&plain), count(&l));
            let of = |m: &BTreeMap<K, usize>, k: K| m.get(&k).copied().unwrap_or(0);
            for (parts, k) in [(K::ConvA, K::ConvAS), (K::ConvM, K::ConvMS), (K::KvPrep, K::KvPrepS), (K::Plan, K::RouteRP)] {
                assert_eq!((of(&a, parts), of(&b, k)), (apps, apps), "{k:?}");
            }
            for k in [K::Save, K::ConvA, K::ConvM, K::KvPrep, K::RouteR, K::Plan, K::W4Comb, K::MGateF] {
                assert!(of(&a, k) >= apps && of(&b, k) == 0, "{k:?}");
            }
            // A mix stays apart only where a message gate or several norms read it.
            let norms = of(&b, K::MixN) + of(&b, K::MixFN) + of(&b, K::MGateFN);
            assert_eq!(of(&b, K::MGateFN), of(&a, K::MGateF));
            assert_eq!(of(&a, K::Norm), of(&b, K::Norm) + norms);
            assert_eq!(of(&a, K::Mix) + of(&a, K::MixF), of(&b, K::Mix) + of(&b, K::MixF) + of(&b, K::MixN) + of(&b, K::MixFN));
            assert!(l.ops.iter().all(|o| match &o.work {
                Work::Tpc(c) if c.kernel == K::Norm => o.inputs[0].dims[2] > 1,
                _ => true,
            }));
            // The saves (4), the experts' sum and the selection of every application, and the norms.
            assert_eq!(plain.ops.len() - l.ops.len(), 6 * apps + norms);
            let written = |l: &Lowered| -> BTreeSet<String> {
                l.ops.iter().flat_map(|o| &o.outputs).map(|v| l.buffers[v.buffer].name.clone()).collect()
            };
            let lost: BTreeSet<String> = written(&plain).difference(&written(&l)).cloned().collect();
            assert!(lost.iter().all(|n| plan::prompt_scratch(n)), "{lost:?}");
            // The selected ids and the experts' sum, and every row a merged norm reads.
            assert_eq!(lost.len(), 2 * apps + norms);
            assert!(l.buffers.iter().all(|b| !lost.contains(&b.name)));
            // The longest chain of launches that wait for each other.
            let chain = |l: &Lowered| {
                let (mut at, mut depth) = (vec![0usize; l.buffers.len()], 0);
                for op in &l.ops {
                    let d = 1 + op.inputs.iter().chain(&op.outputs).map(|v| at[v.buffer]).max().unwrap();
                    op.outputs.iter().for_each(|v| at[v.buffer] = d);
                    depth = depth.max(d);
                }
                depth
            };
            let (long, short) = (chain(&plain), chain(&l));
            eprintln!("step nch={nch}: the longest chain goes from {long} to {short} operations");
            assert!(long >= short + 6 * apps);
            // Values flow as before: a buffer read is written earlier in the step iff it was.
            let order = |l: &Lowered| {
                let mut done = BTreeSet::new();
                let mut fresh = BTreeSet::new();
                for op in &l.ops {
                    for v in &op.inputs {
                        if !done.contains(&v.buffer) {
                            fresh.insert(l.buffers[v.buffer].name.clone());
                        }
                    }
                    done.extend(op.outputs.iter().map(|v| v.buffer));
                }
                fresh
            };
            assert_eq!(order(&plain), order(&l));
        }
    }

    /// A launch stays apart when something else reads what the merge would drop, or when moving it
    /// would pass a launch that touches its operands.
    #[test]
    fn a_launch_with_another_reader_or_a_writer_between_stays() {
        let (plain, d) = step(1);
        let apps = d.n_apps;
        let merged = {
            let mut l = plain.clone();
            fuse(&mut l, &plan::prompt_scratch).unwrap();
            count(&l)
        };
        let find = |l: &Lowered, k: K| l.ops.iter().position(|o| matches!(&o.work, Work::Tpc(c) if c.kernel == k)).unwrap();
        // The mixed row is read twice.
        let mut l = plain.clone();
        let mixed = l.ops[find(&l, K::Mix)].outputs[0].clone();
        let norm = find(&l, K::Norm);
        let mut second = l.ops[norm].clone();
        second.outputs[0].buffer = l.buffers.len();
        l.buffers.push(lower::Buffer { name: "another".into(), bytes: mixed.bytes, persistent: true });
        l.ops.push(second);
        fuse(&mut l, &plan::prompt_scratch).unwrap();
        assert_eq!(count(&l)[&K::MixN], merged[&K::MixN] - 1);
        // An operation between the save and the convolution writes the saved rows.
        let mut l = plain.clone();
        let (s, c) = (find(&l, K::ConvA) - 1, find(&l, K::ConvA));
        let mut between = l.ops[norm].clone();
        between.outputs[0].buffer = l.ops[s].inputs[0].buffer;
        l.ops.insert(c, between);
        l.control.clear();
        fuse(&mut l, &plan::prompt_scratch).unwrap();
        assert_eq!(count(&l)[&K::ConvAS], apps - 1);
        // The rows were saved at another position than the convolution reads.
        let mut l = plain.clone();
        if let Work::Tpc(c) = &mut l.ops[s].work {
            c.scalars[0] += 1;
        }
        fuse(&mut l, &plan::prompt_scratch).unwrap();
        assert_eq!(count(&l)[&K::ConvAS], apps - 1);
        // Nothing is private: only the merges that drop no tensor remain.
        let mut l = plain;
        fuse(&mut l, &|_| false).unwrap();
        let n = count(&l);
        assert_eq!((n.get(&K::MixN), n.get(&K::RouteRP), n.get(&K::ConvMS)), (None, None, None));
        assert_eq!((n[&K::ConvAS], n[&K::KvPrepS]), (apps, apps));
    }
}

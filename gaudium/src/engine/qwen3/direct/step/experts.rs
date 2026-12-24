//! The routed experts of a step: their calls, and the route words of its programs.
//!
//! The firmware reads one word for every MME descriptor of a program that routes, plain ones too,
//! and leaves a plain one as it is when its word is zero (`direct_experts::routes`). So the place of a
//! pass's words follows from the descriptors before it in its program, known once the program is whole.
use super::{Call, Element, Library, Lower, NodeIoView, Result, Section};
use crate::engine::direct_experts::{self, rows::Rows, Buffers, Layer, Pass, SlotShape, Step};
use g2cf_exec::packets::dag::CompactTrain;
use std::{collections::BTreeMap, path::Path};

#[cfg(test)]
pub(in super::super) use crate::engine::direct_experts::routes::ROUTE_ARENA;
pub(super) use crate::engine::direct_experts::routes::Routes;

/// A pass whose calls hold their places in a section.
pub(super) struct Waiting {
    section: usize,
    start: usize,
    pass: Pass,
    layer: Layer,
}

impl Waiting {
    /// Follows its section into another one: `map` has the new section of each old one, and the
    /// calls before it there.
    pub(super) fn moved(&mut self, map: &[(usize, usize)]) -> Result<()> {
        let &(to, at) = map.get(self.section).ok_or("experts without their section")?;
        self.section = to;
        self.start += at;
        Ok(())
    }
}

/// Whether two trains are the same (the SDK's type has no comparison; its text shows every field).
pub(super) fn same(a: &CompactTrain, b: &CompactTrain) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

/// The descriptors of the call `label` of a pass (none for a kernel).
fn descriptors(pass: Pass, label: &str) -> u32 {
    let products = if pass.rows > 8 { 2 * pass.lists() } else { 2 };
    if label.ends_with("W12") || label.ends_with("W3") { (pass.route_words() / products) as u32 } else { 0 }
}

impl Lower<'_> {
    /// Keeps the places of the node's calls, which [`place`] fills.
    pub(super) fn experts(&mut self, n: &NodeIoView<'_>, section: usize) -> Result<()> {
        let ([x, rid, rw, add, w12, w3, scales @ ..], [out, scratch]) = (&n.inputs[..], &n.outputs[..]) else {
            return Err("signature of the experts' node".into());
        };
        let (&[routes, rows], &[_, _, experts]) = (&*rid.dims, &*w12.dims) else {
            return Err("shapes of the experts' node".into());
        };
        let fp8 = super::element(self.g, w12)? == Element::Fp8_143;
        if rows != u64::from(self.v.t) || scales.len() != if fp8 { 2 } else { 0 } {
            return Err(format!("experts over {rows} rows of {}", self.v.t).into());
        }
        let pass = Pass { rows, routes, experts, slots: SlotShape::of_rows(rows) };
        let tensor = |v| self.v.tensor(v);
        let (own, lines) = (pass.scratch(fp8), pass.line_bytes());
        let scratch = tensor(scratch)?;
        if scratch.bytes() != own + lines {
            return Err(format!("{} bytes of expert scratch for {pass:?}", scratch.bytes()).into());
        }
        let layer = Layer {
            rid: tensor(rid)?,
            rw: tensor(rw)?,
            x: tensor(x)?,
            add: tensor(add)?,
            out: tensor(out)?,
            w12: tensor(w12)?,
            w3: tensor(w3)?,
            scales: if let [a, b] = scales { Some([tensor(a)?, tensor(b)?]) } else { None },
            real_rows: None,
            rows_from: None,
            own: Buffers::cut(pass, fp8, scratch.subspan(0, own)?)?,
            lines: if lines > 0 { Some(scratch.subspan(own, lines)?) } else { None },
        };
        let start = self.calls.len();
        self.experts.push(Waiting { section, start, pass, layer });
        // (each place counts the descriptors its call will have)
        self.calls.extend(pass.labels(fp8).iter().map(|l| Call::Waiting(descriptors(pass, l))));
        Ok(())
    }
}

/// Lowers the passes into their places, each section's behind the route words of its descriptors.
// TODO(rusty-bends-overhaul): the word of descriptor `n` of a program is word `n` of its table, and
// a pass publishes exactly the words of its own descriptors.
pub(super) fn place(waiting: Vec<Waiting>, parts: &mut [Section], lib: &mut Library, dir: &Path) -> Result<()> {
    let mut tables = BTreeMap::new();
    for Waiting { section, start, pass, layer } in waiting {
        let part = &mut parts[section];
        let table = match tables.get(&section) {
            Some(&t) => t,
            None => {
                let mut shape = vec![0];
                for c in &part.calls {
                    // (plain descriptors at even places)
                    let routed = matches!(c, Call::Waiting(n) if *n > 0);
                    if routed == (shape.len() % 2 == 1) && routed | (c.tiles() > 0) {
                        shape.push(0);
                    }
                    *shape.last_mut().ok_or("no descriptors")? += c.tiles() + c.routed();
                }
                let t = lib.routes.table(shape)?;
                tables.insert(section, t);
                t
            }
        };
        let before: u32 = part.calls[..start].iter().map(|c| c.tiles() + c.routed()).sum();
        let storage = lib.routes.storage()?;
        if part.pass.replace(pass).is_some_and(|other| other != pass) {
            return Err("expert passes of two shapes in one program".into());
        }
        let steps = direct_experts::lower(pass, &layer, storage, table + 4 * u64::from(before))?;
        let end = start + steps.len();
        let order = part.order.inverse(part.calls.len())?;
        if end > order.len() || (start..end).any(|i| order[i] != i) {
            return Err("experts moved within their program".into());
        }
        let width = Rows::new(pass.rows.min(8).try_into()?)?;
        for (i, step) in (start..).zip(steps) {
            let Call::Waiting(want) = part.calls[i] else { return Err("an expert call without its place".into()) };
            let call = match step {
                Step::Routed(train, n) => Call::Routed(train, n),
                Step::Kernel(p, args, scalars) => {
                    let words = direct_experts::published(p.file, width)?;
                    Call::Expert(lib.texts.load_pinned(p, words, dir)?, args, scalars)
                }
            };
            if call.routed() != want {
                return Err("experts of other descriptors than counted".into());
            }
            part.calls[i] = call;
        }
        // The calls of a pass run in their order or as [`direct_experts::waits`] says, after what is issued before the pass and before
        // what follows it. The SDK infers every other dependency from the tensors.
        // (of a pass of more than eight rows the lists overlap)
        let last = end.min(part.calls.len() - 1);
        let labels = pass.labels(layer.scales.is_some());
        match direct_experts::waits(&labels.iter().map(String::as_str).collect::<Vec<_>>()) {
            Some(after) => {
                part.edges.extend([start, last].into_iter().filter(|&i| i > 0 && (i == start || i == end)).map(|i| (i - 1, i)));
                part.edges.extend(after.iter().enumerate().flat_map(|(i, a)| a.iter().map(move |j| (start + j, start + i))));
            }
            None => part.edges.extend((start.max(1)..=last).map(|i| (i - 1, i))),
        }
    }
    if parts.iter().flat_map(|p| &p.calls).any(|c| matches!(c, Call::Waiting(_))) {
        return Err("an expert pass without its calls".into());
    }
    Ok(())
}

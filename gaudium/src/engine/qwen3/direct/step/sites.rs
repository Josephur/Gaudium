//! Where a prompt program leaves the inputs of every layer's products (FP8 calibration).
//!
//! The ordinary programs serve: activations take turns in the workspace a few layers apart, and a
//! program ends a section before a buffer comes round again.
use super::*;
use crate::engine::{direct_calibrate::Site, fp8_graph::site_widths};
use crate::model_spec::ModelSpec;

/// The sites to read after each of `parts`, the sections of `g` at `v`.
// TODO(rusty-bends-overhaul): every site of every layer is in one section's list, the section that
// writes it, and nothing later in that section writes over it.
pub(in super::super) fn sites(g: &GraphBuilder, v: Views<'_>, parts: &[Section], model: &ModelSpec) -> Result<Vec<Vec<Site>>> {
    let model = &super::super::emitted(model);
    let nodes = g.node_io_views();
    let mut starts = vec![];
    for p in parts {
        let from = starts.last().map_or(0, |&n: &usize| n + 1);
        let n = nodes[from..].iter().position(|n| n.name == p.name).ok_or("a section of no node")?;
        starts.push(from + n);
    }
    if starts.first() != Some(&0) {
        return Err("a program without its first section".into());
    }
    let mut out: Vec<Vec<Site>> = parts.iter().map(|_| vec![]).collect();
    for l in 0..model.n_layers as usize {
        for (site, width) in site_widths(model, l) {
            let name = format!("L{l}_{site}");
            let (at, y) = nodes
                .iter()
                .enumerate()
                .find_map(|(i, n)| n.outputs.iter().find(|y| y.name == name).map(|y| (i, y)))
                .ok_or_else(|| format!("no node writes {name}"))?;
            let span = v.tensor(y)?;
            if *y.dims != [width, u64::from(v.t)] || element(g, y)? != Element::Bf16 || !v.slab.contains(span) {
                return Err(format!("calibration site {name} is not {width} BF16 features in HBM").into());
            }
            let section = starts.partition_point(|&s| s <= at) - 1;
            let end = starts.get(section + 1).copied().unwrap_or(nodes.len());
            let writes = |n: &NodeIoView<'_>| n.outputs.iter().any(|o| v.tensor(o).is_ok_and(|s| s.overlaps(span)));
            if let Some(n) = nodes[at + 1..end].iter().find(|n| writes(n)) {
                return Err(format!("{} writes over calibration site {name} before it is read", n.name).into());
            }
            out[section].push(Site { name, width, span });
        }
    }
    Ok(out)
}

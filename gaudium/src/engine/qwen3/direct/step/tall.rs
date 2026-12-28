//! Two consecutive 512-row prompt tiles, the second one layer behind the
//! first. Each program joins a section of the first tile with the second
//! tile's previous section and list schedules both together, so one tile's
//! products can overlap the other tile's vector work.
//!
//! Neither section touches a view of the other. The second tile keeps its
//! own cross-layer activations, attention-layer pools and projection
//! inputs, and two adjacent layers use disjoint layer pools and recurrence
//! scratch. Building a joint program refuses any shared view. Attention
//! pages run alone, the first tile's before the second's. Both drafter
//! contexts run last, in tile order.
use super::*;
use crate::engine::multi_card::rotation::Uses;

// Built once per load, a few hundred stages; boxing the sections gains nothing.
#[allow(clippy::large_enum_variant)]
pub(in super::super) enum Stage {
    Run(Section, Option<Section>),
    Pages { layer: usize, late: bool },
}

// Held for the whole load; the pages variant only names a layer.
#[allow(clippy::large_enum_variant)]
pub(in super::super) enum Step {
    Run(Compiled),
    Pages { layer: usize, late: bool },
}

/// Give one tile's sections its attention glue: each layer's query work
/// after every call of the section that writes the layer's keys and
/// values, and its fold before every call of the section that reads the
/// layer's output. The SDK infers each new call's edges from its views.
pub(in super::super) fn attach(
    parts: &mut [Section],
    mut glue: std::collections::BTreeMap<usize, pages::Glue>,
) -> Result<()> {
    let found = parts
        .iter()
        .enumerate()
        .filter_map(|(i, p)| pages::layer(&p.name).map(|l| (i, l)))
        .collect::<Vec<_>>();
    for (i, layer) in found {
        let g = glue.remove(&layer).ok_or("missing attention glue")?;
        let ok = |p: &Section, name: String| p.name == name && p.list && p.cost.len() == p.len();
        if i == 0
            || i + 1 >= parts.len()
            || !ok(&parts[i - 1], format!("L{layer}_qg_gemm"))
            || !ok(&parts[i + 1], format!("L{layer}_attn_post"))
        {
            return Err(format!("unexpected sections around L{layer}_qk").into());
        }
        let before = &mut parts[i - 1];
        for (call, cost) in g.query {
            before.calls.push(call);
            before.cost.push(cost.max(1));
        }
        let after = &mut parts[i + 1];
        let n = g.fold.len();
        let (calls, cost): (Vec<_>, Vec<_>) = g.fold.into_iter().unzip();
        after.calls.splice(0..0, calls);
        after.cost.splice(0..0, cost.into_iter().map(|c| c.max(1)));
        for e in &mut after.edges {
            *e = (e.0 + n, e.1 + n);
        }
        for r in &mut after.order.runs {
            r.0 += n;
        }
    }
    if !glue.is_empty() {
        return Err("unused attention glue".into());
    }
    Ok(())
}

/// Stages of both tiles. The last two are the drafter contexts.
#[cfg(test)]
pub(in super::super) fn plan(a: Vec<Section>, b: Vec<Section>) -> Result<Vec<Stage>> {
    plan_for(a, b, false)
}

// TODO(rusty-bends-overhaul): without drafter contexts every section of both
// tiles is still placed exactly once, in the same order as with them.
/// Stages of both tiles. A DFusion seed (`seed`) has no drafter contexts, so
/// its last stage is the second tile's last target section.
pub(in super::super) fn plan_for(a: Vec<Section>, b: Vec<Section>, seed: bool) -> Result<Vec<Stage>> {
    let context = a.last().map(|s| s.name.as_str()) == Some("ctx_concat");
    if a.len() != b.len()
        || a.len() < 3
        || a.iter().zip(&b).any(|(x, y)| x.name != y.name)
        || context == seed
        || a.iter().filter(|s| s.name == "ctx_concat").count() != usize::from(context)
        || a.first().map(|s| s.name.as_str()) != Some("embed")
    {
        return Err("mismatched paired 512-row tiles".into());
    }
    let body = a.len() - usize::from(context);
    let mut a = a.into_iter().map(Some).collect::<Vec<_>>();
    let mut b = b.into_iter().map(Some).collect::<Vec<_>>();
    fn page(s: &Option<Section>) -> Result<Option<usize>> {
        Ok(pages::layer(&s.as_ref().ok_or("repeated prompt section")?.name))
    }
    fn take(v: &mut [Option<Section>], i: usize) -> Result<Section> {
        Ok(v[i].take().ok_or("repeated prompt section")?)
    }
    let (mut i, mut j) = (0, 0);
    let mut out = vec![];
    while i < body || j < body {
        if i < body {
            if let Some(layer) = page(&a[i])? {
                a[i] = None;
                out.push(Stage::Pages { layer, late: false });
                i += 1;
                continue;
            }
        }
        // The second tile's queries also read the first tile's keys, which
        // its earlier section stored.
        if j < i {
            if let Some(layer) = page(&b[j])? {
                b[j] = None;
                out.push(Stage::Pages { layer, late: true });
                j += 1;
                continue;
            }
        }
        if i < body && j < i {
            out.push(Stage::Run(take(&mut a, i)?, Some(take(&mut b, j)?)));
            i += 1;
            j += 1;
        } else if i < body {
            out.push(Stage::Run(take(&mut a, i)?, None));
            i += 1;
        } else {
            out.push(Stage::Run(take(&mut b, j)?, None));
            j += 1;
        }
    }
    if context {
        out.push(Stage::Run(take(&mut a, body)?, None));
        out.push(Stage::Run(take(&mut b, body)?, None));
    }
    Ok(out)
}

// The calls of both sections, the second tile's after the first's, then
// list scheduled together. Edges stay those of each section.
fn joint(b: &DagBinder<'_>, parts: [&Section; 2], lib: &Ready<'_>) -> Result<Vec<Node>> {
    let mut nodes = vec![];
    let mut time = vec![];
    for part in parts {
        let start = nodes.len();
        for mut n in part.gated(&Card(b, lib))? {
            for a in &mut n.after {
                *a += start;
            }
            nodes.push(n);
        }
        time.extend(part.gated_times()?);
    }
    let edges = nodes.iter().map(|n| n.after.clone()).collect::<Vec<_>>();
    let nodes = b
        .with_tiled_dependencies(nodes)
        .map_err(|e| format!("paired tiles: {e}"))?;
    if nodes.len() != edges.len() || nodes.iter().zip(&edges).any(|(n, e)| n.after != *e) {
        return Err("paired 512-row tiles share a view".into());
    }
    let nodes = list::schedule(b, nodes, &time)?;
    #[cfg(feature = "rapid-family")]
    let nodes = crate::engine::rapid_family::record(nodes, || crate::engine::rapid_family::Mode::Reusing(vec![]));
    Ok(nodes)
}

/// `GAUDIUM_DIRECT_PAIR512_ORDER=list` list schedules the calls of both
/// sections together. Otherwise each section keeps its own order and the
/// two tiles' engine queues are merged.
fn merged_queues() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("GAUDIUM_DIRECT_PAIR512_ORDER")
            .map(|v| v.trim() != "list")
            .unwrap_or(true)
    })
}

/// A call's weight when merges are scored, from its list estimate `t` in
/// tenths of a microsecond: matrix products and F32 dense calls at 137%,
/// TPC launches at 112%, and an attention fold at 100 us instead of its
/// list weight. These fit the traced lengths of paired programs better
/// than the list estimates, which were tuned for one tile.
fn scored(op: &Operation, t: u32) -> u32 {
    let (t, percent) = match op {
        Operation::Gemm(_) | Operation::DenseF32(_) | Operation::Fp32(_) => (t, 137),
        Operation::Tpc(_) if t == pages::FOLD_COST => (1000, 112),
        Operation::Tpc(_) => (t, 112),
        _ => (t, 100),
    };
    (u64::from(t) * percent / 100).max(1) as u32
}

/// `GAUDIUM_DIRECT_PAIR512_SCORE=0` merges two tiles' queues by the
/// earliest finish without dispatch barriers. By default more merges are
/// tried and scored by the list estimate, which counts the barrier after
/// every 64 matrix descriptors. Only the issue order changes.
fn scored_merge() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("GAUDIUM_DIRECT_PAIR512_SCORE").map_or(true, |v| v.trim() != "0"))
}

// Each section in its own order, one queue per tile and engine. A call
// leaves its queue once its inputs are expected to be ready.
fn joint_queues(b: &DagBinder<'_>, parts: [&Section; 2], lib: &Ready<'_>) -> Result<Vec<Node>> {
    let build = |part: &Section| -> Result<(Vec<Node>, Vec<u32>)> {
        if part.list {
            list::schedule_timed(b, part.gated(&Card(b, lib))?, &part.gated_times()?)
        } else {
            Ok((part.gated(&Card(b, lib))?, part.gated_times()?))
        }
    };
    let streams = [build(parts[0])?, build(parts[1])?];
    let score_fn: Option<&dyn Fn(&Operation, u32) -> u32> = scored_merge().then_some(&scored);
    let nodes = list::merge_pair(b, streams, &[], score_fn)?;
    #[cfg(feature = "rapid-family")]
    let nodes = crate::engine::rapid_family::record(nodes, || crate::engine::rapid_family::Mode::Reusing(vec![]));
    Ok(nodes)
}

impl Stage {
    /// What its programs use when it runs in `programs` of them ([`Stage::prepare`]). `caches`: those of a layer.
    // TODO(rusty-bends-overhaul): a joint program has the uses of both tiles, and two programs each its tile's.
    pub(in super::super) fn uses(&self, lib: &Library, programs: usize, caches: impl Fn(usize) -> Result<Vec<std::ops::Range<u64>>>) -> Result<Vec<Uses>> {
        Ok(match (self, programs) {
            (Stage::Pages { layer, .. }, 1) => vec![[caches(*layer)?, vec![]]],
            (Stage::Run(a, None), 1) => vec![a.uses(lib)?],
            (Stage::Run(a, Some(b)), 2) => vec![a.uses(lib)?, b.uses(lib)?],
            (Stage::Run(a, Some(b)), 1) => {
                let ([mut reads, mut writes], [more, others]) = (a.uses(lib)?, b.uses(lib)?);
                reads.extend(more);
                writes.extend(others);
                vec![[reads, writes]]
            }
            _ => return Err("a stage of paired tiles in an unknown number of programs".into()),
        })
    }

    /// One joint program, or both sections in tile order when the SDK
    /// refuses to encode them together.
    pub(in super::super) fn prepare(self, s: &mut DagSession, lib: &Ready<'_>) -> Result<Vec<Step>> {
        match self {
            Stage::Pages { layer, late } => Ok(vec![Step::Pages { layer, late }]),
            Stage::Run(a, None) => Ok(vec![Step::Run(a.build(s, lib)?)]),
            Stage::Run(a, Some(b)) => {
                let name = format!("{}+{}", a.name, b.name);
                let prepared = if merged_queues() {
                    s.prepare_tiled_windows(|binder| joint_queues(binder, [&a, &b], lib))
                } else {
                    s.prepare_tiled_windows(|binder| joint(binder, [&a, &b], lib))
                };
                match prepared {
                    Ok(p) => {
                        #[cfg(feature = "rapid-family")]
                        crate::engine::rapid_family::remember(&p);
                        s.verify_program(&p)?;
                        Ok(vec![Step::Run(Compiled {
                            program: p,
                            physical: a.tiles() + b.tiles(),
                            routed: 0,
                            pass: None,
                            page: None,
                            name,
                            names: vec![],
                        })])
                    }
                    Err(e) => {
                        eprintln!("[gaudium] Direct paired T512 {name} runs in two programs: {e}");
                        Ok(vec![Step::Run(a.build(s, lib)?), Step::Run(b.build(s, lib)?)])
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn section(name: &str) -> Section {
        Section {
            order: GateOrder::default(),
            name: name.into(),
            calls: vec![],
            edges: vec![],
            reuse: vec![],
            cost: vec![],
            list: true,
            pass: None,
        }
    }

    fn names(v: &[Stage]) -> Vec<String> {
        v.iter()
            .map(|s| match s {
                Stage::Run(a, None) => a.name.clone(),
                Stage::Run(a, Some(b)) => format!("{}+{}", a.name, b.name),
                Stage::Pages { layer, late } => format!("P{layer}{}", if *late { "b" } else { "a" }),
            })
            .collect()
    }

    #[test]
    fn the_second_tile_trails_by_one_section_and_pages_run_alone() -> Result<()> {
        let tile = || {
            [
                "embed",
                "L0_h_norm",
                "L1_qkvz_gemm",
                "L2_qkvz_gemm",
                "L3_qg_gemm",
                "L3_qk",
                "L3_attn_post",
                "L4_qkvz_gemm",
                "ctx_concat",
            ]
            .map(section)
            .into_iter()
            .collect::<Vec<_>>()
        };
        assert_eq!(pages::layer("L3_qk"), Some(3));
        let got = names(&plan(tile(), tile())?);
        let want = [
            "embed",
            "L0_h_norm+embed",
            "L1_qkvz_gemm+L0_h_norm",
            "L2_qkvz_gemm+L1_qkvz_gemm",
            "L3_qg_gemm+L2_qkvz_gemm",
            "P3a",
            "L3_attn_post+L3_qg_gemm",
            "P3b",
            "L4_qkvz_gemm+L3_attn_post",
            "L4_qkvz_gemm",
            "ctx_concat",
            "ctx_concat",
        ];
        assert_eq!(got, want);
        // A seed's tiles end at the target. Every stage before the two
        // drafter contexts is unchanged, and nothing follows them.
        let seed = || {
            let mut sections = tile();
            sections.pop();
            sections
        };
        assert_eq!(names(&plan_for(seed(), seed(), true)?), want[..want.len() - 2]);
        // A drafter context in a seed, or its absence elsewhere, is refused.
        assert!(plan_for(tile(), tile(), true).is_err());
        assert!(plan_for(seed(), seed(), false).is_err());
        assert!(plan(seed(), seed()).is_err());
        assert!(plan_for(seed(), tile(), true).is_err());
        let twice = || {
            let mut sections = tile();
            sections.insert(4, section("ctx_concat"));
            sections
        };
        assert!(plan(twice(), twice()).is_err());
        Ok(())
    }
}

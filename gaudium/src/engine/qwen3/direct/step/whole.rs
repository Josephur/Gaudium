//! Steps of a long context in few programs: everything of the target up to the last norm of a one-row
//! step, or up to the accepted rows of a verify step, and then the readout or the drafter's sections.
//!
//! The paged attention of `pages` runs a program per layer and group, and a load that routes
//! experts then has a hundred programs a step past the first page, each with its own launch. Its
//! owner takes programs of several completion windows, so the whole step fits in one, with its
//! attention over the first groups of the K/V cache. A program of every number of groups takes
//! hundreds of command pages, so a load prepares the one of its whole context first, which every
//! position can run, and then those that save the most, while there is room.
use super::*;
use crate::engine::{direct_spare::{saving_order, LeftOut}, qwen3::direct::layout::Layout};

/// Whether a load runs its steps past the first page in whole programs.
pub(in super::super) fn applies(l: &Layout) -> bool {
    l.long() && l.geom.experts > 0 && !l.kv8()
}

/// Joins the target's sections of a step into one program, with the attention of `pages` in place of
/// the one-page one, and leaves the readout and the drafter's sections their own.
// TODO(rusty-bends-overhaul): every call and edge of the step is in one of the programs once,
// in its order, but for the replaced attention.
pub(super) fn join(mut parts: Vec<Section>, waiting: &mut [experts::Waiting], v: &Views<'_>, lib: &mut Library, dir: &Path) -> Result<Vec<Section>> {
    let groups = v.whole.ok_or("no groups to join a step over")?;
    let drafts = draft_sections(&v.layout.geom, v.t).len();
    if v.t != 1 && drafts == 0 || v.t >= 64 || !applies(v.layout) || v.attention != super::super::commands::Attention::Full || v.pair || v.packed {
        return Err("only a one-row or verify step of a long load with experts is one program".into());
    }
    if !parts.last().is_some_and(|p| if v.t == 1 { p.name == "logits_gemm" } else { p.is_readout() }) {
        return Err("a step without its readout".into());
    }
    let own = parts.split_off(parts.len().checked_sub(drafts + 1).ok_or("a step without its drafter")?);
    let mut attention = pages::whole(v, groups.into(), lib, dir)?.into_iter();
    let mut out = Section { order: GateOrder::default(), name: format!("step T{} G{groups}", v.t), calls: vec![], edges: vec![], reuse: vec![], cost: vec![], list: false, pass: None };
    let mut map = vec![];
    for p in parts {
        if !p.reuse.is_empty() || p.list {
            return Err(format!("{} cannot be part of a whole step", p.name).into());
        }
        let at = out.calls.len();
        map.push((0, at));
        let (calls, edges) = match p.page() {
            Some(_) => attention.next().ok_or("attention of more layers than the model has")?,
            None => (p.calls, p.edges),
        };
        out.calls.extend(calls);
        out.edges.extend(edges.into_iter().map(|(a, b)| (a + at, b + at)));
        out.order.runs.extend(p.order.runs.into_iter().map(|(a, r)| (a + at, r)));
    }
    if attention.next().is_some() {
        return Err("a step without the attention of every layer".into());
    }
    map.extend((1..=own.len()).map(|i| (i, 0)));
    waiting.iter_mut().try_for_each(|w| w.moved(&map))?;
    Ok(std::iter::once(out).chain(own).collect())
}

/// Whole steps of some widths over the same groups, each for the two banks of the recurrent state.
pub(in super::super) struct Form {
    pub groups: u32,
    pub steps: Vec<(u32, [Vec<Section>; 2])>,
}

/// The whole steps a load may prepare, in the order to prepare them.
pub(in super::super) struct Steps {
    pub forms: Vec<Form>,
    pub left: LeftOut,
}

/// What [`Steps::left`] calls the steps of `rows` rows it had no room of a kind for.
pub(in super::super) fn kind(rows: u32, room: &str) -> String {
    format!("{rows}-row steps ({room}) over groups")
}

impl Steps {
    /// Lowers the steps of the graphs `gs`, by their rows, whose run tables the pool holds beside
    /// `tables`: first those of every width over the whole context, all or none, then the shorter
    /// ones of each width in turn. Without the first the load needs the programs `alone`, so their
    /// tables come before any other step's.
    // TODO(rusty-bends-overhaul): with the first form every position of the context has a program of
    // every width, whichever others there are.
    pub(in super::super) fn plan<'a>(
        gs: &[(u32, &GraphBuilder)],
        l: &Layout,
        slab: Span,
        lib: &mut Library,
        dir: &Path,
        mut tables: Tables,
        alone: impl IntoIterator<Item = &'a Section>,
    ) -> Result<Self> {
        let mut out = Self { forms: vec![], left: LeftOut::default() };
        let all = u32::try_from(l.paged_groups())?;
        let mut lowered = |t: u32, g: &GraphBuilder, n: u32| -> Result<[Vec<Section>; 2]> {
            let mut step = |odd| -> Result<Vec<Section>> {
                let v = Views { whole: Some(n), ..l.bind(slab, t, odd)? };
                let mut parts = lib.alternative(|lib| lower(g, v, lib, dir, false))?;
                if t > 1 {
                    // (a load has the drafter's readout once, beside its short form)
                    parts.pop();
                }
                Ok(parts)
            };
            Ok([step(false)?, step(true)?])
        };
        let mut fits = |tables: &mut Tables, groups: u32, gs: &[(u32, &GraphBuilder)]| -> Result<bool> {
            let steps = gs.iter().map(|&(t, g)| Ok((t, lowered(t, g, groups)?))).collect::<Result<Vec<_>>>()?;
            let fit = tables.fit(steps.iter().flat_map(|(_, both)| both).flatten())?;
            if fit {
                out.forms.push(Form { groups, steps });
            }
            Ok(fit)
        };
        if !fits(&mut tables, all, gs)? {
            alone.into_iter().try_for_each(|p| tables.add(p))?;
            gs.iter().for_each(|(t, _)| out.left.add(kind(*t, "run tables"), all.to_string()));
        }
        for g in gs {
            let mut full = false;
            for n in saving_order(all).into_iter().filter(|&n| n != all) {
                full = full || !fits(&mut tables, n, &[*g])?;
                if full {
                    out.left.add(kind(g.0, "run tables"), n.to_string());
                }
            }
        }
        Ok(out)
    }
}

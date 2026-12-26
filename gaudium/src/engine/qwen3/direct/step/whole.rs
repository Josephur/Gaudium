//! Steps of a long context in few programs: everything of the target up to the last norm of a one-row
//! step, or up to the accepted rows of a verify step, and then the readout or the drafter's sections.
//!
//! The paged attention of `pages` runs programs of its own for every layer and group, each with its
//! own launch, and the engines wait at the end of each. In a whole step every layer's attention
//! over the first pages of the K/V caches is part of the step's program (`direct_pages::joint`), so
//! the matrix engines work on the next page while the TPCs make the probabilities of one. A program
//! of every number of pages takes thousands of command pages, so a load prepares the one of its
//! whole context first, which every position can run, and then those that save the most, while
//! there is room.
use super::*;
use crate::engine::{direct_spare::{merged, saving_order, LeftOut}, qwen3::direct::layout::Layout};
use pages::Reach;

/// The most calls of one program: the SDK takes as many nodes.
const CALLS: usize = 4096;
/// More calls than a layer has beside its attention.
const REST: usize = 128;

/// Whether a load runs its steps past the first page in whole programs.
pub(in super::super) fn applies(l: &Layout) -> bool {
    l.long() && !l.packs()
}

/// Whether a program with `calls` calls has no room for another layer of a step over `reach`. The
/// layer then starts the next program.
// TODO(rusty-bends-overhaul): no program of a whole step has more calls than the SDK takes.
pub(super) fn full(v: &Views<'_>, reach: Reach, calls: usize) -> bool {
    calls + v.layout.attend().reply_steps(v.t, reach.count().into()) + REST > CALLS
}

/// Names the target's programs of a whole step. The readout and the drafter's sections keep theirs.
pub(super) fn name(parts: &mut [Section], v: &Views<'_>, reach: Reach) -> Result<()> {
    let drafts = draft_sections(&v.layout.geom, v.t).len();
    if v.t != 1 && drafts == 0 || v.t >= 64 || !applies(v.layout) || v.attention != super::super::commands::Attention::Full || v.pair || v.packed {
        return Err("only a one-row or verify step of a long load runs in whole programs".into());
    }
    if !parts.last().is_some_and(|p| if v.t == 1 { p.name == "logits_gemm" } else { p.is_readout() }) {
        return Err("a step without its readout".into());
    }
    let own = parts.len().checked_sub(drafts + 1).filter(|&n| n > 0).ok_or("a step without its drafter")?;
    for (i, p) in parts[..own].iter_mut().enumerate() {
        p.name = format!("step T{} P{} {i}", v.t, reach.count());
    }
    Ok(())
}

/// Whole steps of some widths over the same pages, each for the two banks of the recurrent state.
pub(in super::super) struct Form {
    pub pages: u32,
    pub steps: Vec<(u32, [Vec<Section>; 2])>,
}

/// The whole steps a load may prepare, in the order to prepare them.
pub(in super::super) struct Steps {
    pub forms: Vec<Form>,
    pub left: LeftOut,
}

/// What [`Steps::left`] calls the steps of `rows` rows it had no room of a kind for.
pub(in super::super) fn kind(rows: u32, room: &str) -> String {
    format!("{rows}-row steps ({room}) over pages")
}

/// The numbers of pages that have whole steps of their own in a context of `all` pages, in the order
/// to prepare them: all of the first eight, then four to every doubling.
// TODO(rusty-bends-overhaul): the first is `all`, and none is listed twice.
pub(super) fn sizes(all: u32) -> Vec<u32> {
    let own = |n: u32| n == all || n.is_multiple_of((n.next_power_of_two() / 8).max(1));
    saving_order(all).into_iter().filter(|&n| own(n)).collect()
}

/// The share of a load's steps that run in `t` rows: with a drafter hardly any has one row.
fn share(rows: &[u32], t: u32) -> f64 {
    if t == 1 && rows.len() > 1 { 0.125 } else { 1.0 }
}

/// The steps of the widths `rows` over less than `all` pages, in the order to prepare them: places
/// in `rows` and numbers of pages.
// TODO(rusty-bends-overhaul): every width has every size below `all` once.
fn order(rows: &[u32], all: u32) -> Vec<(usize, u32)> {
    let kinds: Vec<_> = rows.iter().map(|&t| (share(rows, t), sizes(all))).collect();
    merged(&kinds).into_iter().filter(|x| x.1 != all).collect()
}

/// About the command pages of the whole steps a load should have room for: of every width over the
/// whole context and the powers of two, those of one row beside a drafter over every other one.
/// Loads of the 8B and the 27B took 3 to 3.5 pages a layer and 0.8 to 0.85 for each page of keys of
/// an attention layer, for each bank of the recurrent state. It only decides how many shorter views
/// a load has. (Both banks run the same program now, `sides`: what the second one took is left for
/// more of the steps, not for shorter views.)
pub(in super::super) fn wanted(l: &Layout, rows: &[u32]) -> Result<usize> {
    let all = u32::try_from(l.kv_rows() / super::super::KV_CHUNK)?;
    let geom = &l.geom;
    let (layers, attention) = (geom.layers, geom.attention.len());
    let banks = if geom.recurs() { 2 } else { 1 };
    let step = |n: u32| banks * (7 * layers / 2 + (17 * attention * n as usize).div_ceil(20));
    let powers = |by: usize| (0..32).map(|b| 1 << b).filter(|&n| n < all).rev().step_by(by).map(step).sum::<usize>() + step(all);
    Ok(rows.iter().map(|&t| powers(if share(rows, t) < 1.0 { 2 } else { 1 })).sum())
}

impl Steps {
    /// Lowers the steps of the graphs `gs`, by their rows, whose run tables the pool holds beside
    /// `tables`: first those of every width over the whole context, all or none, then the shorter
    /// ones in the [`order`] of what they save. Without the first the load needs the programs
    /// `alone`, so their tables come before any other step's. `sram`: where the scores and probabilities go.
    // TODO(rusty-bends-overhaul): with the first form every position of the context has a program of
    // every width, whichever others there are.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn plan<'a>(
        gs: &[(u32, &GraphBuilder)],
        l: &Layout,
        slab: Span,
        sram: Option<Span>,
        lib: &mut Library,
        dir: &Path,
        mut tables: Tables,
        alone: impl IntoIterator<Item = &'a Section>,
    ) -> Result<Self> {
        let mut out = Self { forms: vec![], left: LeftOut::default() };
        let all = u32::try_from(l.kv_rows() / super::super::KV_CHUNK)?;
        let mut lowered = |t: u32, g: &GraphBuilder, n: u32| -> Result<[Vec<Section>; 2]> {
            let mut step = |odd| -> Result<Vec<Section>> {
                let v = Views { whole: Some(Reach::pages(n)?), slots: sram, ..l.bind(slab, t, odd)? };
                let mut parts = lib.alternative(|lib| lower(g, v, lib, dir, false))?;
                if t > 1 {
                    // (a load has the drafter's readout once, beside its short form)
                    parts.pop();
                }
                Ok(parts)
            };
            Ok([step(false)?, step(true)?])
        };
        let mut fits = |tables: &mut Tables, pages: u32, gs: &[(u32, &GraphBuilder)]| -> Result<bool> {
            let steps = gs.iter().map(|&(t, g)| Ok((t, lowered(t, g, pages)?))).collect::<Result<Vec<_>>>()?;
            let fit = tables.fit(steps.iter().flat_map(|(_, both)| both).flatten())?;
            if fit {
                out.forms.push(Form { pages, steps });
            }
            Ok(fit)
        };
        if !fits(&mut tables, all, gs)? {
            alone.into_iter().try_for_each(|p| tables.add(p))?;
            gs.iter().for_each(|(t, _)| out.left.add(kind(*t, "run tables"), all.to_string()));
        }
        let mut full = vec![false; gs.len()];
        for (i, n) in order(&gs.iter().map(|g| g.0).collect::<Vec<_>>(), all) {
            full[i] = full[i] || !fits(&mut tables, n, &[gs[i]])?;
            if full[i] {
                out.left.add(kind(gs[i].0, "run tables"), n.to_string());
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // A load with a drafter prepares the drafted widths in turns, and one row where it saves as much.
    #[test]
    fn every_width_has_every_size_once_and_the_drafted_ones_go_first() {
        for all in 1..=128 {
            for rows in [&[1][..], &[16, 8, 1], &[8, 1]] {
                let got = order(rows, all);
                for i in 0..rows.len() {
                    let own: Vec<_> = got.iter().filter(|x| x.0 == i).map(|x| x.1).collect();
                    assert_eq!(own, sizes(all)[1..], "{rows:?} {all}");
                }
            }
        }
        assert_eq!(order(&[16, 8, 1], 64)[..8], [(0, 16), (1, 16), (0, 4), (1, 4), (0, 32), (1, 32), (2, 16), (0, 8)]);
    }

    /// A whole step is one program for both sides of the convolution rows, in every kind of load, and
    /// nothing else in it touches them. Only a one-row step whose layer outputs change their place
    /// (`split_k0`) stays two.
    #[test]
    fn both_sides_of_the_kept_rows_have_one_program() -> Result<()> {
        use crate::engine::qwen3::direct::{graphs_at, plan_context, program_context, sides, tests, KV_CHUNK};
        use g2cf_exec::arena::Arena;
        const CTX: u64 = 65_536;
        let of_27b = |fp8: bool, kv8: bool| -> Result<_> {
            let (s, mut d) = tests::model(fp8);
            plan_context(&mut d, CTX)?;
            let gs = graphs_at(&s, &d, program_context(CTX));
            let l = Layout::plan_ctx(&gs, true, CTX, kv8)?;
            Ok((gs, l))
        };
        let check = |(gs, mut l): (Vec<(u32, GraphBuilder)>, Layout)| -> Result<()> {
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let word = l.fields[sides::KEPT_ROW].offset + slab.address();
            assert!(word.is_multiple_of(4) && word >= slab.address() + l.state_end);
            for split in [false, true] {
                l.split_k0 = split;
                for (t, g) in gs.iter().filter(|(t, _)| *t == 1 || *t <= 16 && l.geom.draft_layers > 0) {
                    for n in [1, u32::try_from(l.kv_rows() / KV_CHUNK)?] {
                        let mut lib = Library::unread();
                        let mut step = |odd| {
                            let slots = if l.geom.experts > 0 { None } else { Some(Arena::sram(48 << 20)?.backing().subspan(14 << 20, pages::score_sram(l.geom.heads()))?) };
                            lower(g, Views { whole: Some(Reach::pages(n)?), slots, ..l.bind(slab, *t, odd)? }, &mut lib, "".as_ref(), false)
                        };
                        let both = [step(false)?, step(true)?];
                        let own = |parts: &[Section]| parts.iter().filter(|p| p.name.starts_with("step ")).count();
                        assert!(own(&both[0]) > 0 && both[0].len() == both[1].len());
                        let same = both[0].iter().zip(&both[1]).filter(|(a, _)| a.name.starts_with("step ")).all(|(a, b)| a.identical(b));
                        assert_eq!(same, !(split && *t == 1), "{t} rows over {n} pages, split {split}");
                        for layer in l.geom.recurrent() {
                            let (kept, _) = sides::span(&l, slab, layer)?;
                            let mut uses = vec![];
                            for c in both[0].iter().flat_map(|p| &p.calls) {
                                if let Call::Kernel(slot, io) = c {
                                    if io.iter().any(|x| x.buffer.overlaps(kept)) {
                                        // (a drafted step has them last, one row in front of its state and its output)
                                        uses.push((lib.texts.programs[*slot].file, io[2].buffer.address(), io[io.len() - if *t == 1 { 5 } else { 1 }].buffer));
                                    }
                                }
                            }
                            let file = match (*t == 1, l.geom.experts > 0, gs[0].1.fp8_weights()) {
                                (true, true, false) => "gdn_ones_k16r2_gaudi2.o",
                                (true, true, true) => "gdn_ones_fp8_k16r2_gaudi2.o",
                                (true, false, false) => "gdn_ones_gaudi2.o",
                                (true, false, true) => "gdn_ones_fp8_gaudi2.o",
                                (false, true, _) => "gdn_prepgs_k16r2_gaudi2.o",
                                (false, false, _) => "gdn_prepgs_gaudi2.o",
                            };
                            assert_eq!(uses, [(file, word, kept)], "layer {layer}, {t} rows over {n} pages");
                        }
                    }
                }
            }
            Ok(())
        };
        std::thread::scope(|s| {
            let check = &check;
            let runs = [
                s.spawn(move || of_27b(true, false).and_then(check).map_err(|e| e.to_string())),
                s.spawn(move || of_27b(false, false).and_then(check).map_err(|e| e.to_string())),
                s.spawn(move || of_27b(true, true).and_then(check).map_err(|e| e.to_string())),
                s.spawn(move || tests::load_35b(true, CTX, true).and_then(check).map_err(|e| e.to_string())),
                s.spawn(move || tests::load_35b(false, CTX, false).and_then(check).map_err(|e| e.to_string())),
            ];
            runs.into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    #[test]
    fn a_context_has_steps_of_its_own_size_and_few_shorter_ones() {
        for all in 1..=256 {
            let mut own = sizes(all);
            assert_eq!(own[0], all);
            own.sort_unstable();
            assert!(own.windows(2).all(|w| w[0] < w[1] && 4 * w[1] <= 5 * w[0].max(8)), "{all}: {own:?}");
        }
        let mut own = sizes(64);
        own.sort_unstable();
        assert_eq!(own, [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64]);
    }
}

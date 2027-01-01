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
use crate::engine::{direct_spare::{merged, saving_order, sizes, LeftOut}, qwen3::direct::layout::Layout};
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
// TODO(proof #1217): no program of a whole step has more calls than the SDK takes.
pub(super) fn full(v: &Views<'_>, reach: Reach, calls: usize) -> bool {
    calls + v.layout.attend().reply_steps(v.t, reach.count().into()) + REST > CALLS
}

/// Names the target's programs of a whole step. The readout and the drafter's sections keep theirs.
pub(super) fn name(parts: &mut [Section], v: &Views<'_>, reach: Reach) -> Result<()> {
    let drafts = draft_sections(&v.layout.geom, v.t).len();
    if v.t != 1 && drafts == 0 || v.t >= 64 || !applies(v.layout) || v.attention != super::super::commands::Attention::Full || v.pair || v.packed {
        return Err("only a one-row or verify step of a long load runs in whole programs".into());
    }
    if !parts.last().is_some_and(|p| if v.t == 1 { matches!(p.name.as_str(), "logits_gemm" | "h_final_lmcast") } else { p.is_readout() }) {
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

/// The share of a load's steps that run in `t` rows: with a drafter hardly any has one row.
fn share(rows: &[u32], t: u32) -> f64 {
    if t == 1 && rows.len() > 1 { 0.125 } else { 1.0 }
}

/// The steps of the widths `rows` over less than `all` pages, in the order to prepare them: places
/// in `rows` and numbers of pages.
// TODO(proof #1217): every width has every size below `all` once.
fn order(rows: &[u32], all: u32) -> Vec<(usize, u32)> {
    let kinds: Vec<_> = rows.iter().map(|&t| (share(rows, t), saving_order(&sizes(all)))).collect();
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

/// How much of [`Section::pages`] a whole step takes, in thousandths: 69 to 81 in the four loads the test below counts.
const TAKEN: usize = 74;

/// About the command pages of the whole steps of `gs` over `n` pages of keys, one step each: lowered
/// as a load lowers them, without a kernel or a card. (The readout and the drafter's programs are
/// the same in every step, so a load has them once.)
pub(super) fn pages_of(gs: &[(u32, &GraphBuilder)], l: &Layout, n: u32) -> Result<Vec<usize>> {
    use g2cf_exec::arena::Arena;
    let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
    let sram = if l.geom.experts > 0 { None } else { Some(Arena::sram(48 << 20)?.backing().subspan(14 << 20, pages::score_sram(l.geom.heads()))?) };
    let mut lib = Library::unread();
    let mut one = |&(t, g): &(u32, &GraphBuilder)| -> Result<usize> {
        let mut own: Vec<Section> = vec![];
        for odd in [false, true] {
            let v = Views { whole: Some(Reach::pages(n)?), slots: sram, ..l.bind(slab, t, odd)? };
            for p in lib.alternative(|lib| lower(g, v, lib, Path::new(""), false))? {
                if p.name.starts_with("step ") && !own.iter().any(|q| q.identical(&p)) {
                    own.push(p);
                }
            }
        }
        Ok(own.iter().map(Section::pages).sum())
    };
    gs.iter().map(&mut one).collect()
}

/// About the command pages that whole steps of every size a load may have would take, for the graphs
/// `gs` of its steps: a page of keys more takes the same in every step of a width.
pub(in super::super) fn every_step(gs: &[(u32, &GraphBuilder)], l: &Layout) -> Result<usize> {
    let all = u32::try_from(l.kv_rows() / super::super::KV_CHUNK)?;
    let ends = [pages_of(gs, l, 1)?, pages_of(gs, l, all)?];
    let calls: usize = (0..gs.len()).map(|i| sizes(all).into_iter().map(|n| between([ends[0][i], ends[1][i]], n, all)).sum::<usize>()).sum();
    Ok(calls * TAKEN / 1000)
}

/// What a step over `n` of `all` pages has, from what those over one and over all have.
fn between([one, last]: [usize; 2], n: u32, all: u32) -> usize {
    one + last.saturating_sub(one) * (n as usize - 1) / (all as usize - 1).max(1)
}

impl Steps {
    /// Lowers the steps of the graphs `gs`, by their rows, whose run tables the pool holds beside
    /// `tables`: first those of every width over the whole context, all or none, then the shorter
    /// ones in the [`order`] of what they save. Without the first the load needs the programs
    /// `alone`, so their tables come before any other step's. `sram`: where the scores and probabilities go.
    // TODO(proof #1217): with the first form every position of the context has a program of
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
                    assert_eq!(own, saving_order(&sizes(all))[1..], "{rows:?} {all}");
                }
            }
        }
        assert_eq!(order(&[16, 8, 1], 64)[..8], [(0, 16), (1, 16), (0, 4), (1, 4), (0, 32), (1, 32), (2, 16), (0, 8)]);
    }

    // What four loads took on a card for the whole steps they had, against what is counted for the same steps.
    #[test]
    fn the_counted_pages_of_whole_steps_are_those_a_card_took() -> Result<()> {
        use crate::engine::qwen3::direct::{graphs_at, plan_context, program_context, tests, KV_CHUNK};
        let dense = |ctx: u64, (s, mut d): (crate::model_spec::ModelSpec, crate::engine::qwen3::spec::dspine::DSpineCfg)| -> Result<_> {
            plan_context(&mut d, ctx)?;
            let gs = graphs_at(&s, &d, program_context(ctx));
            let l = Layout::plan_ctx(&gs, true, ctx, &s)?;
            Ok((gs, l))
        };
        const SMALL: &[u32] = &[1, 2, 3, 4, 5, 6, 7, 8, 10, 12];
        const FAR: &[u32] = &[1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64];
        let drafted = |more: &[u32]| [&[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16], more].concat();
        let powers = |most: u32| (0..).map(|b| 1 << b).take_while(|&n| n <= most).collect::<Vec<_>>();
        let loads = [
            ("27B 262,144", dense(262_144, tests::model(true))?, vec![(1, vec![2, 4, 16, 32, 64]), (8, FAR.to_vec()), (16, FAR.to_vec())], 15_373),
            ("8B 131,072", dense(131_072, tests::model_8b_in(true))?, vec![(1, powers(32)), (8, drafted(&[20, 32])), (16, drafted(&[20, 32]))], 13_940),
            ("8B 49,152", dense(49_152, tests::model_8b_in(true))?, vec![(1, SMALL.to_vec()), (8, SMALL.to_vec()), (16, SMALL.to_vec())], 8_235),
            ("35B 262,144", tests::load_35b(true, 262_144, true)?, vec![(1, vec![2, 4, 8, 16, 32, 64]), (8, [SMALL, &[14, 16, 32, 64]].concat().into_iter().filter(|n| *n != 7).collect())], 10_906),
        ];
        let mut far = vec![];
        for (name, (gs, l), had, took) in &loads {
            let start = std::time::Instant::now();
            let all = u32::try_from(l.kv_rows() / KV_CHUNK)?;
            let graphs: Vec<_> = had.iter().map(|(t, _)| Ok((*t, &gs.iter().find(|g| g.0 == *t).ok_or("no graph")?.1))).collect::<Result<_>>()?;
            let [one, last] = [pages_of(&graphs, l, 1)?, pages_of(&graphs, l, all)?];
            let calls: usize = had.iter().enumerate().flat_map(|(i, (_, own))| own.iter().map(move |&n| (i, n))).map(|(i, n)| between([one[i], last[i]], n, all)).sum();
            let counted = calls * TAKEN / 1000;
            eprintln!("{name}: {one:?} to {last:?}, {calls} calls' pages, {counted} counted, {took} taken; every step {}, {:.2} s", every_step(&graphs, l)?, start.elapsed().as_secs_f64());
            if counted.abs_diff(*took) * 7 >= *took {
                far.push(format!("{name}: {counted} counted, {took} taken"));
            }
        }
        assert!(far.is_empty(), "{far:?}");
        Ok(())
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
                                (true, false, true) => "gdn_ones_fp8c_gaudi2.o",
                                (false, true, _) => "gdn_prepgs_k16r2_gaudi2.o",
                                (false, false, false) => "gdn_prepgs_gaudi2.o",
                                (false, false, true) => "gdn_prepgsc_gaudi2.o",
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
}

//! The command memory of a load, counted from its own programs: lowered as the load
//! lowers them, without a kernel object or a card, at the SDK's bound of each call. The sizes the
//! command sets were measured for keep their measured pages (`commands::measured`).
use super::super::commands::{Attention, Forms, Group};
use super::*;
use crate::engine::qwen3::direct::{layout::Layout, sampler};
use g2cf_exec::arena::Arena;

/// How far [`Section::pages`] is above what the card takes: the 27B's sets took 7.0 to 8.7 of 100
/// counted pages. A load whose programs take more than is billed fails with the pages it lacked.
const SHARE: usize = 11;

/// Command pages, estimated from the calls of the programs, and code windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct Bill {
    /// The full view of every width, both draft heads, the samplers and the prompt pairs.
    pub required: usize,
    /// Each optional set, by `Group as usize`.
    pub groups: [usize; 8],
    /// At most a window for each kernel text.
    pub windows: usize,
    /// Paged attention of a long context: what every load prepares of it, and what its one-row,
    /// its eight-row, its short prompt programs and the shorter programs of one group add, each
    /// beside those before it.
    pub paged: [usize; 5],
    /// The programs route experts, so their owner has less room (`commands::Profile`).
    pub routed: bool,
}

impl Section {
    /// The command pages of the program if no two of its calls shared one.
    // TODO(rusty-bends-overhaul): never below the pages the SDK takes for the section: a product
    // has a page per tile, a kernel two and one for its waits, and each call one signal at most.
    pub(super) fn pages(&self) -> usize {
        self.calls
            .iter()
            .map(|c| match c {
                Call::Project(Operation::DenseF32(_)) => 2,
                Call::Project(_) => c.tiles() as usize + 1,
                Call::Routed(_, n) | Call::Waiting(n) => *n as usize + 1,
                Call::Cast(..) | Call::Kernel(..) | Call::Expert(..) => 3,
            })
            .sum()
    }
}

/// The bill of the programs `gs` of a layout. `verifies`: the verify widths the load runs.
// TODO(rusty-bends-overhaul): every program `runtime::run` prepares from these graphs is in
// `required` or in its own group.
pub(in super::super) fn bill(gs: &[(u32, GraphBuilder)], l: &Layout, verifies: impl Fn(u32) -> bool) -> Result<Bill> {
    count(gs, l, verifies, &mut Library::unread(), Path::new(""))
}

fn count(gs: &[(u32, GraphBuilder)], l: &Layout, verifies: impl Fn(u32) -> bool, lib: &mut Library, dir: &Path) -> Result<Bill> {
    if l.kv8() || l.long() && l.paired() {
        return Err("only attention of BF16 K/V and unpaired tiles is counted".into());
    }
    let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
    let native = match l.recurrence_bytes() {
        0 => None,
        n => Some(Arena::hbm(slab.address() + l.bytes.next_multiple_of(1 << 21), n)?.backing()),
    };
    let mut out = Bill { required: 0, groups: [0; 8], windows: 0, paged: [0; 5], routed: l.geom.experts > 0 };
    // a load prepares equal sections once
    let mut bank: BTreeMap<String, Vec<Section>> = BTreeMap::new();
    let mut fresh = |parts: Vec<Section>| -> usize {
        let mut pages = 0;
        for p in parts {
            let same = bank.entry(p.name.clone()).or_default();
            if !same.iter().any(|q| q.identical(&p)) {
                pages += p.pages();
                same.push(p);
            }
        }
        pages
    };
    for (t, g) in gs {
        let t = *t;
        if matches!(t, 8 | 16) && !verifies(t) {
            continue;
        }
        if t <= 16 {
            let parts = lower(&sampler::graph(t, l.geom.vocab), l.bind(slab, t, false)?, lib, dir, false)?;
            out.required += parts.iter().map(Section::pages).sum::<usize>();
        }
        for view in [Attention::Full, Attention::Early, Attention::K1, Attention::K2, Attention::K3] {
            let group = match (view, t <= 16) {
                (Attention::Full, _) => None,
                (Attention::Early, true) => Some(Group::Decode),
                (Attention::Early, false) => Some(Group::Prompt),
                (Attention::K1, true) => Some(Group::Decode1K),
                (Attention::K2, true) => Some(Group::Decode2K),
                (Attention::K3, true) => Some(Group::Decode3K),
                _ => continue,
            };
            if t == 512 && group.is_some() {
                continue;
            }
            // (one page of positions runs 512 rows of packed texts only)
            if t == 512 && !l.long() {
                continue;
            }
            for odd in [false, true] {
                let v = Views { attention: view, ..l.bind(slab, t, odd)? };
                let mut parts = lower(g, v, lib, dir, false)?;
                if matches!(t, 8 | 16) && !l.seed {
                    let head = parts.pop().ok_or("missing readout")?;
                    if view == Attention::Full {
                        // the full head, and the shortlisted one, which is never longer
                        out.required += 2 * head.pages();
                    }
                }
                parts.retain(|p| p.page().is_none() || !l.only_pages(t));
                let pages = fresh(parts);
                *group.map_or(&mut out.required, |g| &mut out.groups[g as usize]) += pages;
                if native.is_some() && matches!(t, 128 | 256) && view == Attention::Early && !odd {
                    out.required += fresh(lower(g, Views { native, ..v }, lib, dir, false)?);
                }
            }
        }
        if l.packs() {
            out.required += fresh(lower(g, Views { attention: Attention::Early, packed: true, ..l.bind(slab, t, false)? }, lib, dir, false)?);
        }
        if t as usize == stagger::ROWS && l.pairs() {
            // a pair whose recurrences run in one batch, and the tail pair of a recurrence
            for (kind, second, middle) in [(native.is_some(), None, Group::Tail2K), (true, native, Group::Paired2K)] {
                if !kind {
                    continue;
                }
                for (view, group) in [(Attention::Full, None), (Attention::Early, Some(Group::Pairs)), (Attention::K2, Some(middle))] {
                    let v = Views { native: second, attention: view, ..l.bind(slab, t, false)? };
                    let stages = stagger::paired(g, v, second, lib, dir)?;
                    let pages = stages.iter().filter(|s| group.is_none() || s.has_attention()).map(stagger::Stage::pages).sum::<usize>();
                    *group.map_or(&mut out.required, |g| &mut out.groups[g as usize]) += pages;
                }
            }
        }
    }
    if l.long() {
        let mut forms = Forms::NONE;
        let mut before = 0;
        let sets: [fn(&mut Forms); 5] = [|_| (), |f| f.one = true, |f| f.eight = true, |f| f.short = true, |f| f.tails = 1];
        // The slots and retained values a load gives the halved pipeline.
        let slots = Some(Arena::sram(48 << 20)?.backing().subspan(14 << 20, pages::prob_sram(l.geom.heads()))?).filter(|_| l.half_attention() && l.tall() && pages::sram_prob());
        let values8 = match pages::values8_bytes(l) {
            0 => None,
            n => Some(Arena::hbm(slab.address() + (l.bytes + l.recurrence_bytes()).next_multiple_of(1 << 30), n)?.backing()),
        };
        for (n, set) in out.paged.iter_mut().zip(sets) {
            set(&mut forms);
            let all = pages::Plan::new(l, slab, lib, dir, slots, values8, forms)?.pages();
            *n = all.checked_sub(before).ok_or("a form takes programs away")?;
            before = all;
        }
    }
    // TODO(rusty-bends-overhaul): no set is billed below what the card took for the same calls.
    for n in std::iter::once(&mut out.required).chain(&mut out.groups) {
        *n = n.div_ceil(SHARE);
    }
    let texts: BTreeSet<_> = lib.texts.programs.iter().map(|p| p.spec.text_sha384).chain(lib.texts.pinned.iter().map(|p| p.0.spec.text_sha384)).collect();
    out.windows = texts.len() + lib.casts.len();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen3::direct::{commands::Profile, graphs, graphs_at, plan_context, program_context, seed_graphs, tests, KV_CHUNK};

    /// The count is never below the pages the card took for the programs it was measured with.
    #[test]
    fn the_count_covers_the_measured_pages_of_the_27b() -> Result<()> {
        for fp8 in [false, true] {
            let (s, d) = tests::model(fp8);
            let gs = graphs(&s, &d);
            let l = Layout::plan(&gs, true)?;
            let b = bill(&gs, &l, |_| true)?;
            let p = Profile { fp8, kv8: false, tall: false, prefix: false, images: false, encoder: None, park: 0, lanes: None, drafter: 0, counted: None, steer: false };
            eprintln!("27B fp8={fp8}: {b:?} for {:?}", p.required_pages());
            let [required, groups @ ..] = p.required_pages();
            for (count, measured) in [b.required].iter().chain(&b.groups).zip([required].iter().chain(&groups)) {
                assert!(count >= measured && *count <= measured + measured / 2, "{count} for {measured}");
            }
        }
        Ok(())
    }

    /// The count of paged attention is never below the pages the card took for the 27B's: BF16 in
    /// every form, at 3, 8 and 16 groups, without 512-row tiles.
    #[test]
    fn the_paged_count_covers_the_measured_pages_of_the_27b() -> Result<()> {
        let (s, _) = tests::model(false);
        for (groups, measured) in [(3, 955), (8, 2205), (16, 4205)] {
            let ctx = groups * pages::GROUP_ROWS;
            let gs: Vec<_> = seed_graphs(&s, program_context(ctx)).into_iter().filter(|g| g.0 != 512).collect();
            let l = Layout::plan_seed_ctx(&gs, false, ctx, false)?;
            assert_eq!(l.paged_groups(), groups);
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let n = pages::Plan::new(&l, slab, &mut Library::unread(), "".as_ref(), None, None, Forms::all(groups))?.pages();
            eprintln!("{groups} groups: {n} counted, {measured} measured");
            assert!(n >= measured && n <= measured + measured / 2, "{n} for {measured}");
        }
        Ok(())
    }

    /// The same of FP8 weights: the split programs of the 512-row tile, whose products wait for the
    /// last reader of their slot, with every shorter one.
    #[test]
    fn the_paged_count_covers_the_measured_pages_of_the_fp8_27b() -> Result<()> {
        let (s, _) = tests::model(true);
        for (groups, measured) in [(3, 2243), (8, 5593), (16, 10_953)] {
            let ctx = groups * pages::GROUP_ROWS;
            let gs = seed_graphs(&s, program_context(ctx));
            let l = Layout::plan_seed_ctx(&gs, false, ctx, false)?;
            assert_eq!((l.paged_groups(), l.half_attention()), (groups, true));
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let sram = Arena::sram(48 << 20)?.backing().subspan(14 << 20, pages::prob_sram(l.geom.heads()))?;
            let values8 = Arena::hbm(slab.address() + l.bytes.next_multiple_of(1 << 21), pages::values8_bytes(&l))?.backing();
            let n = pages::Plan::new(&l, slab, &mut Library::unread(), "".as_ref(), Some(sram), Some(values8), Forms::all(groups))?.pages();
            eprintln!("FP8, {groups} groups: {n} counted, {measured} measured");
            assert!(n >= measured && n <= measured + measured / 2, "{n} for {measured}");
        }
        Ok(())
    }

    /// The 8B's programs at 40,960 positions (part of a group of pages) and at its most, in BF16 and
    /// FP8, with and without its drafter and 512-row tiles, fit the command arena with every
    /// optional set, or in FP8 with 512-row tiles with the first of them.
    #[test]
    fn the_long_programs_of_the_8b_fit() -> Result<()> {
        let forms = tests::forms_8b();
        for (form, ctx) in [(0, 40_960), (0, 131_072), (1, 131_072), (2, 131_072)] {
            for (seed, tall) in [(false, false), (false, true), (true, true)] {
                let (form, s, mut d) = forms[form].clone();
                let fp8 = s.fp8_weights;
                plan_context(&mut d, ctx)?;
                let program = program_context(ctx);
                let mut gs = if seed { seed_graphs(&s, program) } else { graphs_at(&s, &d, program) };
                gs.retain(|g| tall || g.0 != 512);
                let l = if seed { Layout::plan_seed_ctx(&gs, true, ctx, false)? } else { Layout::plan_ctx(&gs, true, ctx, false)? };
                assert_eq!((l.long(), l.tall(), l.context()), (true, tall, ctx));
                let b = bill(&gs, &l, |_| !seed)?;
                let prefix = crate::engine::qwen3::direct::reuse::pages(&l, None)?[0];
                let p = Profile { fp8, kv8: false, tall, prefix: true, images: false, encoder: None, park: 0, lanes: None, drafter: 0, counted: Some((b, prefix)), steer: false };
                let sets = p.for_context(l.paged_groups())?;
                let last = sets.last().ok_or("no set")?;
                eprintln!("8B {ctx} {form} seed={seed} tall={tall}: {b:?}, prefix {prefix}, {:.2} GiB, {:?} {:?}", l.bytes as f64 / (1u64 << 30) as f64, last.forms, last.plan.footprint());
                assert!(last.forms.one && last.forms.eight && last.forms.short);
                let all = 0xff & !(1 << Group::Tail2K as u16);
                if fp8 && tall {
                    // the halved attention of eight heads takes the room of the last sets
                    let first = 1 << Group::Prompt as u16 | 1 << Group::Decode as u16 | 1 << Group::Decode1K as u16;
                    assert_eq!((last.coverage.mask() & first, last.forms.tails.min(4)), (first, 4));
                } else {
                    assert_eq!((last.coverage.mask(), last.forms.tails), (all, 0));
                }
            }
        }
        Ok(())
    }

    /// The kernels as built carry the texts the 8B's programs name, in the windows billed.
    #[test]
    #[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
    fn the_8b_lowers_with_the_built_kernels() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let sizes = [(KV_CHUNK, false), (KV_CHUNK, true), (32_768, false), (131_072, false), (131_072, true)];
        for ((_, s, mut d), (ctx, seed)) in tests::forms_8b().into_iter().flat_map(|f| sizes.map(|s| (f.clone(), s))) {
            plan_context(&mut d, ctx)?;
            let program = program_context(ctx);
            let gs = if seed { seed_graphs(&s, program) } else { graphs_at(&s, &d, program) };
            let l = if seed { Layout::plan_seed_ctx(&gs, true, ctx, false)? } else { Layout::plan_ctx(&gs, true, ctx, false)? };
            let mut lib = Library::new();
            let read = count(&gs, &l, |_| !seed, &mut lib, dir.as_ref())?;
            assert_eq!(read, bill(&gs, &l, |_| !seed)?);
            assert!(lib.window_kernels()?.len() <= read.windows, "{ctx}: {} of {}", lib.window_kernels()?.len(), read.windows);
        }
        Ok(())
    }

    /// The 27B takes a DFlash2 drafter through the same programs. Its loads bill the pages and code
    /// windows measured with the DSpine, so those of this drafter must not take more.
    // TODO(rusty-bends-overhaul): a load never bills less command memory than its programs take.
    fn dflash2_27b(fp8: bool, ctx: u64, lib: &mut Library, dir: &Path) -> Result<()> {
        let (s, mut spine) = tests::model(fp8);
        let program = program_context(ctx);
        let narrow = |mut gs: Vec<(u32, GraphBuilder)>| {
            // (a 512-row BF16 tile is two halves with a bill of its own)
            gs.retain(|(t, _)| fp8 || *t != 512);
            gs
        };
        let gs = narrow(crate::engine::qwen3::direct::drafter_graphs(&s, &tests::dflash2_27b(ctx), program));
        let l = Layout::plan_ctx(&gs, true, ctx, false)?;
        assert_eq!((l.geom.draft_layers, l.geom.draft_rows, l.geom.experts), (5, 8, 0));
        let own = count(&gs, &l, |t| t == 8, lib, dir)?;
        plan_context(&mut spine, ctx)?;
        let gs = narrow(graphs_at(&s, &spine, program));
        let k = Layout::plan_ctx(&gs, true, ctx, false)?;
        let other = bill(&gs, &k, |_| true)?;
        eprintln!("27B fp8={fp8} {ctx}: DFlash2 {:.2} GiB, {own:?}; DSpine {:.2} GiB, {other:?}", l.bytes as f64 / (1u64 << 30) as f64, k.bytes as f64 / (1u64 << 30) as f64);
        assert!(own.required <= other.required && own.windows <= other.windows);
        assert!(own.groups.iter().zip(&other.groups).chain(own.paged.iter().zip(&other.paged)).all(|(a, b)| a <= b));
        Ok(())
    }

    #[test]
    fn the_27b_lowers_with_a_dflash2_drafter() -> Result<()> {
        // (the paired tiles of a long FP8 load have no count)
        [(false, KV_CHUNK), (true, KV_CHUNK), (false, 262_144)].into_iter().try_for_each(|(fp8, ctx)| {
            dflash2_27b(fp8, ctx, &mut Library::unread(), "".as_ref()).map_err(|e| format!("fp8={fp8} {ctx}: {e}").into())
        })
    }

    #[test]
    #[ignore = "requires the pinned Direct objects in GAUDIUM_KERNELS, no card"]
    fn the_27b_lowers_with_a_dflash2_drafter_and_the_built_kernels() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        [(true, KV_CHUNK), (false, 262_144)].into_iter().try_for_each(|(fp8, ctx)| dflash2_27b(fp8, ctx, &mut Library::new(), dir.as_ref()))
    }

    /// Every program of the 35B binds with the kernels as built: each launch under its kernel's
    /// contract, and no program writes a byte twice, which an owner that routes experts refuses.
    #[test]
    #[ignore = "requires the pinned Direct objects in GAUDIUM_KERNELS, no card"]
    fn the_35b_binds_with_the_built_kernels() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        std::thread::scope(|s| {
            let runs = LOADS_35B.map(|(fp8, ctx, drafts)| {
                let dir = &dir;
                s.spawn(move || bind_35b(fp8, ctx, drafts, dir.as_ref()).map_err(|e| format!("fp8={fp8} {ctx} drafts={drafts}: {e}")))
            });
            runs.into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    /// The loads of the 35B: weights in FP8, context, and whether it has its drafter.
    const LOADS_35B: [(bool, u64, bool); 7] = [
        (false, KV_CHUNK, false), (true, KV_CHUNK, false), (false, 262_144, false), (true, 262_144, false),
        (true, KV_CHUNK, true), (false, 262_144, true), (true, 262_144, true),
    ];
    /// The verify widths of a load of the 35B.
    fn verifies_35b(drafts: bool) -> impl Fn(u32) -> bool {
        move |t| drafts && t == 8
    }

    fn bind_35b(fp8: bool, ctx: u64, drafts: bool, dir: &Path) -> Result<()> {
        use g2cf_exec::tpc::KERNEL_BYTES;
        let (gs, l) = tests::load_35b(fp8, ctx, drafts)?;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let routes = Arena::hbm(0x1001_60f0_0000_0000, super::super::ROUTE_ARENA)?.backing();
        let text = Arena::hbm(0x1001_60f8_0000_0000, 1024 * KERNEL_BYTES)?.backing();
        let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20)?.backing();
        let mut lib = Library::new();
        lib.route_into(experts::Routes::new(routes));
        let mut parts = vec![];
        for (t, g) in &gs {
            if *t <= 16 {
                parts.extend(lower(&sampler::graph(*t, l.geom.vocab), l.bind(slab, *t, false)?, &mut lib, dir, false)?);
            }
            for view in [Attention::Full, Attention::Early, Attention::K1, Attention::K2, Attention::K3] {
                if *t == 512 && (view != Attention::Full || !l.long()) || *t > 16 && !matches!(view, Attention::Full | Attention::Early) {
                    continue;
                }
                for odd in [false, true] {
                    let list = lower(g, Views { attention: view, ..l.bind(slab, *t, odd)? }, &mut lib, dir, false)?;
                    parts.extend(list.into_iter().filter(|p| p.page().is_none() || !l.only_pages(*t)));
                }
            }
        }
        let paged = if l.long() { Some(pages::Plan::new(&l, slab, &mut lib, dir, None, None, Forms::all(l.paged_groups()))?) } else { None };
        if whole::applies(&l) {
            // every whole one-row step, with the kernels of the paged one-row programs
            let texts = (lib.texts.programs.len(), lib.texts.pinned.len());
            let steps = whole::Steps::plan(&steps_35b(&gs, drafts), &l, slab, &mut lib, dir, Tables::default(), &[])?;
            assert_eq!(steps.forms[0].steps.len(), 1 + usize::from(drafts));
            assert_eq!(texts, (lib.texts.programs.len(), lib.texts.pinned.len()));
            parts.extend(steps.forms.into_iter().flat_map(|f| f.steps).flat_map(|s| s.1).flatten());
        }
        let parts: Vec<&Section> = parts.iter().chain(paged.iter().flat_map(|p| p.sections()).map(|(_, s)| s)).collect();
        let check = |parts: &[&Section]| -> Result<(usize, u32)> {
            let host = host::Host::new(&lib, &[slab, routes], text, commands)?;
            let (mut routed, mut most) = (0, 0);
            for p in parts {
                assert!(p.reuse.is_empty(), "{}", p.name);
                assert!(!p.calls.iter().any(|c| matches!(c, Call::Project(Operation::DenseF32(_)))), "{}", p.name);
                let nodes = host.check(p)?;
                assert_eq!(nodes.len(), p.len());
                if p.routed() > 0 {
                    routed += 1;
                    assert!(host::Host::routes_in_place(&nodes), "{} of {ctx}, fp8={fp8}", p.name);
                } else {
                    let n = host.completions(&nodes).map_err(|e| format!("{}: {e}", p.name))?;
                    most = most.max(n);
                }
            }
            Ok((routed, most))
        };
        // (the edges of a whole step take the SDK seconds, so several threads share the programs)
        const THREADS: usize = 6;
        let (routed, most) = std::thread::scope(|s| {
            let runs = [(); THREADS].iter().enumerate().map(|(i, _)| {
                let own: Vec<&Section> = parts.iter().skip(i).step_by(THREADS).copied().collect();
                let check = &check;
                s.spawn(move || check(&own).map_err(|e| e.to_string()))
            });
            runs.collect::<Vec<_>>().into_iter().try_fold((0, 0), |(routed, most), r| {
                let (n, m) = r.join().map_err(|_| "a check panicked".to_owned())??;
                Ok::<_, String>((routed + n, most.max(m)))
            })
        })?;
        eprintln!("fp8={fp8} {ctx} drafts={drafts}: {routed} routed programs, at most {most} completions in another");
        // (an owner that routes experts takes at most that many in a program without any)
        assert!(most < 128, "{most}");
        assert!(routed > 100, "{routed}");
        Ok(())
    }

    /// A load that embeds the texts of an 8B has prompt programs alone, in every width at every
    /// context, and they fit the command arena with every optional set.
    fn embedding(ctx: u64, fp8: bool, lib: &mut Library, dir: &Path) -> Result<()> {
        use crate::engine::qwen3::direct::{engine::Proposals, layout::{Layout, PACK_BOUNDS, PACK_POS}, runtime};
        let s = crate::model_spec::ModelSpec { fp8_weights: fp8, ..tests::model_8b().0 };
        let (gs, l) = Proposals::Embed { deep: 0 }.layout(&s, ctx, false, true)?;
        assert_eq!(gs.iter().map(|g| g.0).collect::<Vec<_>>(), [64, 128, 256, 512]);
        assert_eq!((l.packs(), l.seed, l.tall(), l.context()), (true, true, ctx > KV_CHUNK, ctx));
        // long texts of FP8 weights are read as a generating load reads its prompts
        assert_eq!((l.half_attention(), crate::engine::qwen3::direct::step::pages::values8_bytes(&l) > 0), (fp8, fp8 && l.long()), "{:?}", l.geom.heads());
        for absent in ["W_lm", "logits", "tokens", "samp_f"] {
            assert!(!l.fields.contains_key(absent), "{absent}");
        }
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        for (t, g) in &gs {
            let v = Views { attention: Attention::Early, packed: true, ..l.bind(slab, *t, false)? };
            let parts = lower(g, v, lib, dir, false).map_err(|e| format!("T{t}: {e}"))?;
            let [pos, bounds, cursor] = [PACK_POS, PACK_BOUNDS, "cursor"].map(|n| v.resolve(n).map(|s| s.address()));
            let (pos, bounds, cursor) = (pos?, bounds?, cursor?);
            let mut reads = [0; 3];
            for (_, io) in parts.iter().flat_map(|p| &p.calls).filter_map(|c| match c { Call::Kernel(k, io) => Some((k, io)), _ => None }) {
                for x in io {
                    for (n, at) in reads.iter_mut().zip([pos, bounds, cursor]) {
                        *n += usize::from(x.buffer.address() == at);
                    }
                }
            }
            assert_eq!(reads, [l.geom.layers, l.geom.layers, 0], "T{t}");
            for bad in [Views { attention: Attention::Full, ..v }, Views { pair: true, ..v }] {
                assert!(lower(g, bad, lib, dir, false).is_err());
            }
        }
        let b = count(&gs, &l, |_| false, lib, dir)?;
        let p = Profile { fp8, kv8: false, tall: l.tall(), prefix: false, images: false, encoder: None, park: 0, lanes: None, drafter: 0, counted: Some((b, 0)), steer: false };
        let sets = p.for_context(l.paged_groups())?;
        let last = sets.last().ok_or("no set")?;
        eprintln!("embeddings {ctx} fp8={fp8}: {b:?}, {:.2} GiB, {:?} {:?}", l.bytes as f64 / (1u64 << 30) as f64, last.forms, last.plan.footprint());
        // no width below 64 rows is billed or planned
        assert_eq!(b.paged[1..=2], [0, 0]);
        // the short views are optional: the FP8 tails of the longest context come first
        assert_eq!(last.forms.short || last.forms.tails == 4, l.long());
        let (_, ledger) = runtime::memory(&l, 0, last.plan)?;
        crate::engine::qwen3::direct::engine::report(&l, 0, ledger, last.plan)?;
        // a generating load has no such inputs, so no packed program
        let gs = seed_graphs(&s, program_context(ctx));
        let l = Layout::plan_seed_ctx(&gs, false, ctx, false)?;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        assert!(!l.packs());
        let v = Views { attention: Attention::Early, packed: true, ..l.bind(slab, 64, false)? };
        assert!(lower(&gs[3].1, v, lib, dir, false).is_err());
        Ok(())
    }

    #[test]
    fn a_load_that_embeds_has_prompt_programs_alone() -> Result<()> {
        let one = |fp8: bool, ctx: u64| embedding(ctx, fp8, &mut Library::unread(), "".as_ref()).map_err(|e| format!("{ctx} fp8={fp8}: {e}"));
        std::thread::scope(|s| {
            let runs = [KV_CHUNK, 2 * KV_CHUNK, 40_960, 262_144].map(|ctx| [false, true].map(|fp8| s.spawn(move || one(fp8, ctx))));
            runs.into_iter().flatten().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Direct objects in GAUDIUM_KERNELS, no card"]
    fn the_embedding_programs_lower_with_the_built_kernels() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        [(KV_CHUNK, false), (KV_CHUNK, true), (262_144, false), (262_144, true)].into_iter().try_for_each(|(ctx, fp8)| embedding(ctx, fp8, &mut Library::new(), dir.as_ref()))
    }

    /// A prompt tile keeps the inputs of its products in SRAM, as a load runs it, in each form.
    #[test]
    fn the_prompt_tiles_of_the_8b_lower_with_their_sram() -> Result<()> {
        use crate::engine::qwen3::direct::layout::Local;
        for (form, s, mut d) in tests::forms_8b() {
            plan_context(&mut d, 131_072)?;
            let gs = graphs_at(&s, &d, program_context(131_072));
            let l = Layout::plan_ctx(&gs, true, 131_072, false)?;
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let native = Arena::hbm(slab.address() + l.bytes, chunk::storage(l.prompt_rows))?.backing();
            let mut sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
            let bank = sram.persistent(Local::bytes(s.fp8_weights, l.half_attention()), 128)?;
            let bank = Local::new(bank, s.fp8_weights, l.half_attention(), &l.geom)?;
            for (t, g) in gs.iter().filter(|(t, _)| matches!(t, 256 | 512)) {
                let v = Views { local: Some(bank.rows(*t)?), native: Some(native), ..l.bind(slab, *t, false)? };
                lower(g, v, &mut Library::unread(), "".as_ref(), false).map_err(|e| format!("{form} T{t}: {e}"))?;
            }
        }
        Ok(())
    }

    /// The 8B's programs lower with and without its drafter, and fit the command arena.
    #[test]
    fn the_programs_of_the_8b_are_counted() -> Result<()> {
        for ((form, s, d), seed) in tests::forms_8b().into_iter().flat_map(|f| [(f.clone(), false), (f, true)]) {
            let fp8 = s.fp8_weights;
            let gs = if seed { seed_graphs(&s, KV_CHUNK) } else { graphs(&s, &d) };
            let l = if seed { Layout::plan_seed_ctx(&gs, true, KV_CHUNK, false)? } else { Layout::plan(&gs, true)? };
            assert_eq!(l.recurrence_bytes(), 0);
            let b = bill(&gs, &l, |_| !seed)?;
            eprintln!("8B {form} seed={seed}: {b:?}, {} HBM", l.bytes);
            let p = Profile { fp8, kv8: false, tall: false, prefix: true, images: false, encoder: None, park: 0, lanes: None, drafter: 0, counted: Some((b, 200)), steer: false };
            assert_eq!(p.choices()?.last().ok_or("no set")?.coverage.mask(), 0xff & !(1 << Group::Tail2K as u16));
        }
        Ok(())
    }

    /// Every program of the 35B but its experts lowers at one page of positions and at all it has,
    /// in BF16 and FP8, and fits the command arena with every optional set.
    #[test]
    fn the_programs_of_the_35b_lower() -> Result<()> {
        std::thread::scope(|s| {
            let runs = LOADS_35B.map(|(fp8, ctx, drafts)| s.spawn(move || lower_35b(fp8, ctx, drafts).map_err(|e| format!("fp8={fp8} {ctx} drafts={drafts}: {e}"))));
            runs.into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    fn lower_35b(fp8: bool, ctx: u64, drafts: bool) -> Result<()> {
        let (gs, l) = tests::load_35b(fp8, ctx, drafts)?;
        let own = (l.geom.draft_layers, l.geom.draft_rows, l.geom.draft_context, l.geom.split_ring());
        assert_eq!(own, if !drafts { (0, 0, 0, false) } else { (6, 8, if l.long() { 4352 } else { KV_CHUNK }, false) });
        assert_eq!((l.geom.recurrence, l.geom.recurrent_widths(), l.geom.experts), ([16, 32], [8192, 4096], 256));
        assert_eq!((l.geom.hidden, l.geom.inter, l.geom.layers, l.geom.attention.len()), (2048, 512, 40, 10));
        assert_eq!((l.geom.kv_heads, l.geom.queries, l.geom.head), (2, 8, 256));
        // no workspace of the native recurrence, and no pairs of 512-row tiles
        assert_eq!((l.recurrence_bytes(), l.paired(), l.half_attention()), (0, false, false));
        assert_eq!(l.tall(), ctx > KV_CHUNK);
        let prefix = crate::engine::qwen3::direct::reuse::pages(&l, None)?[0];
        let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
        eprintln!(
            "35B fp8={fp8} {ctx} drafts={drafts}: {:.2} GiB, weights {:.2}, K/V {:.2}, state {:.2}, prefix {:.2} in {prefix} pages",
            gib(l.bytes), gib(l.weight_bytes), gib(l.kv_bytes), gib(l.state_end - l.weight_bytes - l.kv_bytes), gib(crate::engine::qwen3::direct::reuse::size(&l)?),
        );
        // (without a drafter of its own, also one that would verify in both widths)
        for verifies in if drafts { vec![true] } else { vec![false, true] } {
            let widths = |t: u32| verifies && (!drafts || t == 8);
            let b = bill(&gs, &l, widths)?;
            assert!(b.routed);
            let p = Profile { fp8, kv8: false, tall: l.tall(), prefix: true, images: false, encoder: None, park: 0, lanes: None, drafter: 0, counted: Some((b, prefix)), steer: false };
            let sets = p.for_context(l.paged_groups());
            eprintln!("35B fp8={fp8} {ctx} drafts={drafts} verifies={verifies}: {b:?}, {:?}", sets.as_ref().map(|s| s.last().map(|c| (c.coverage.mask(), c.forms, c.plan.footprint()))));
            assert!(!sets?.is_empty());
            let [pages, own] = tables_35b(&gs, &l, widths)?;
            // TODO(rusty-bends-overhaul): the run tables of the programs a load prepares fit the
            // SDK's pool. (Those of a drafter's verify widths do not yet, beside every other.)
            assert!(verifies || pages <= 128, "{pages} pages of run tables");
            // (without the separate one-row programs past the first page, room for whole steps)
            assert!(verifies || !l.long() || pages - own <= 112, "{pages} pages of run tables, {own} of one-row steps");
        }
        // 262,144 positions, one kept set and the scratch are below what the card has free
        assert!(l.bytes < 95 << 30, "{}", l.bytes);
        Ok(())
    }

    /// The run tables of the programs every load prepares, those of steps past the first page by
    /// themselves.
    fn tables_35b(gs: &[(u32, GraphBuilder)], l: &Layout, verifies: impl Fn(u32) -> bool) -> Result<[usize; 2]> {
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let (mut lib, mut tables, mut line, mut own) = (Library::unread(), Tables::default(), String::new(), 0);
        for view in [Attention::Full, Attention::Early, Attention::K1, Attention::K2, Attention::K3] {
            for (t, g) in gs {
                if matches!(t, 8 | 16) && !verifies(*t) || *t == 512 && view != Attention::Full || *t > 16 && !matches!(view, Attention::Full | Attention::Early) {
                    continue;
                }
                let (mut most, before) = (0, tables.pages());
                for odd in [false, true] {
                    for p in &lower(g, Views { attention: view, ..l.bind(slab, *t, odd)? }, &mut lib, "".as_ref(), false)? {
                        most = most.max(tables::runs(p)?.len());
                        tables.add(p)?;
                    }
                }
                let new = tables.pages() - before;
                if view == Attention::Full && *t <= 16 {
                    own += new;
                }
                line += &format!("; {view:?} T{t}: {new} new pages, at most {most} runs");
            }
        }
        eprintln!("tables 35B {} drafter layers {}: {} pages, route words {}{line}", l.context(), l.geom.draft_layers, tables.pages(), lib.routes.taken());
        Ok([tables.pages(), own])
    }

    /// The graphs of the whole steps of a load of the 35B, as a load names them.
    fn steps_35b(gs: &[(u32, GraphBuilder)], drafts: bool) -> Vec<(u32, &GraphBuilder)> {
        gs.iter().filter(|(t, _)| *t == 1 || verifies_35b(drafts)(*t)).map(|(t, g)| (*t, g)).rev().collect()
    }

    // Whole steps are lowered while the pool of run tables holds them: the one over the
    // whole context first, so whatever else is left out, every position has one.
    #[test]
    fn the_whole_steps_of_the_35b_leave_out_what_has_no_run_table() -> Result<()> {
        std::thread::scope(|s| {
            let runs = [(true, 262_144, false), (false, 262_144, false), (true, 131_072, false), (false, 65_536, false), (true, 262_144, true), (false, 32_768, true)];
            let runs = runs.map(|(fp8, ctx, drafts)| s.spawn(move || whole_35b(fp8, ctx, drafts).map_err(|e| format!("fp8={fp8} {ctx} drafts={drafts}: {e}"))));
            runs.into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    fn whole_35b(fp8: bool, ctx: u64, drafts: bool) -> Result<()> {
        let (gs, l) = tests::load_35b(fp8, ctx, drafts)?;
        assert!(whole::applies(&l));
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let graphs = steps_35b(&gs, drafts);
        let mut lib = Library::unread();
        let mut alone = BTreeMap::new();
        for (t, g) in &graphs {
            for odd in [false, true] {
                let mut parts = lower(g, l.bind(slab, *t, odd)?, &mut lib, "".as_ref(), false)?;
                // the drafter's readout is prepared by itself
                parts.truncate(parts.len() - usize::from(*t > 1));
                alone.insert((*t, odd), parts);
            }
        }
        let all = l.paged_groups() as u32;
        for used in [0, 100, 112, 124, 126, 127, 128] {
            let mut tables = Tables::default();
            tables.fill(used);
            let steps = whole::Steps::plan(&graphs, &l, slab, &mut lib, "".as_ref(), tables.clone(), alone.values().flatten())?;
            let have: Vec<_> = steps.forms.iter().map(|f| (f.groups, f.steps.iter().map(|s| s.0).collect::<Vec<_>>())).collect();
            // the first form has every width, the others one each, and what is not there is named
            let widest = have.first().is_some_and(|f| f.0 == all);
            assert!(!widest || have[0].1 == graphs.iter().map(|g| g.0).collect::<Vec<_>>(), "{have:?}");
            assert!(have.iter().skip(1).all(|f| f.0 < all && f.1.len() == 1), "{have:?}");
            assert_eq!(steps.left.is_empty(), have.len() == 1 + graphs.len() * (all as usize - 1), "{have:?}");
            for f in &steps.forms {
                let mut own = tables.clone();
                assert!(own.fit(f.steps.iter().flat_map(|s| &s.1).flatten())?);
                for (t, both) in &f.steps {
                    for (odd, parts) in [false, true].into_iter().zip(both) {
                        // one program for the target, and the last ones of the separate steps
                        let same = &alone[&(*t, odd)];
                        assert_eq!(parts.len(), if *t == 1 { 2 } else { 3 }, "T{t}");
                        assert!(parts[1..].iter().rev().zip(same.iter().rev()).all(|(a, b)| a.identical(b)), "T{t}");
                    }
                }
            }
            if !drafts {
                assert_eq!(widest, used <= 126, "{have:?}");
                assert!(!widest || have.len() == (all as usize).min((128 - used) / 2), "{have:?} in {used}");
                assert!(widest || have.is_empty(), "{have:?}");
            }
            eprintln!("35B fp8={fp8} {ctx} drafts={drafts}: whole steps {have:?} beside {used} pages of tables, {}; route words {}", steps.left, lib.routes.taken());
        }
        Ok(())
    }
}

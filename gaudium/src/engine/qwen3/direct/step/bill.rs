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
    pub groups: [usize; 7],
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
    // TODO(proof #1217): never below the pages the SDK takes for the section: a product
    // has a page per tile, a kernel two and one for its waits, and each call one signal at most.
    pub(in super::super) fn pages(&self) -> usize {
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
// TODO(proof #1217): every program `runtime::run` prepares from these graphs is in
// `required` or in its own group.
pub(in super::super) fn bill(gs: &[(u32, GraphBuilder)], l: &Layout, verifies: impl Fn(u32) -> bool) -> Result<Bill> {
    count(gs, l, verifies, &mut Library::unread(), Path::new(""))
}

fn count(gs: &[(u32, GraphBuilder)], l: &Layout, verifies: impl Fn(u32) -> bool, lib: &mut Library, dir: &Path) -> Result<Bill> {
    if l.long() && l.paired() {
        return Err("only attention of unpaired tiles is counted".into());
    }
    let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
    let mut out = Bill { required: 0, groups: [0; 7], windows: 0, paged: [0; 5], routed: l.geom.experts > 0 };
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
        if t <= 16 && !l.tail() {
            for g in [sampler::graph(t, l.geom.vocab), sampler::lists(t, l.geom.vocab)] {
                let parts = lower(&g, l.bind(slab, t, false)?, lib, dir, false)?;
                out.required += parts.iter().map(Section::pages).sum::<usize>();
            }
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
            // (FP8 K/V has the full view only)
            if (t == 512 || l.kv8()) && group.is_some() {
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
            }
        }
        if l.packs() {
            out.required += fresh(lower(g, Views { attention: Attention::Early, packed: true, ..l.bind(slab, t, false)? }, lib, dir, false)?);
        }
        if t as usize == stagger::ROWS && l.pairs() {
            for (view, group) in [(Attention::Full, None), (Attention::Early, Some(Group::Pairs)), (Attention::K2, Some(Group::Paired2K))] {
                let v = Views { attention: view, ..l.bind(slab, t, false)? };
                let stages = stagger::paired(g, v, lib, dir)?;
                let pages = stages.iter().filter(|s| group.is_none() || s.has_attention()).map(stagger::Stage::pages).sum::<usize>();
                *group.map_or(&mut out.required, |g| &mut out.groups[g as usize]) += pages;
            }
        }
    }
    if whole::applies(l) {
        // A whole step takes the pages that are left, but it sums the heads of a layer with a kernel
        // of its own.
        let slots = Some(Arena::sram(48 << 20)?.backing().subspan(14 << 20, pages::score_sram(l.geom.heads()))?).filter(|_| l.geom.experts == 0);
        for (t, g) in gs.iter().filter(|(t, _)| *t == 1 || *t <= 16 && verifies(*t) && !draft_sections(&l.geom, *t).is_empty()) {
            let v = Views { whole: Some(pages::Reach::pages(1)?), slots, ..l.bind(slab, *t, false)? };
            lib.alternative(|lib| lower(g, v, lib, dir, false))?;
        }
    }
    if l.long() {
        let mut forms = Forms::NONE;
        let mut before = 0;
        let sets: [fn(&mut Forms); 5] = [|_| (), |f| f.one = true, |f| f.eight = true, |f| f.short = true, |f| f.tails = 1];
        // The slots a load gives the 512-row pipeline over FP8 values.
        let slots = Some(Arena::sram(48 << 20)?.backing().subspan(14 << 20, pages::score_sram(l.geom.heads()))?).filter(|_| l.half_attention() && l.tall());
        for (n, set) in out.paged.iter_mut().zip(sets) {
            set(&mut forms);
            let all = pages::Plan::new(l, slab, lib, dir, slots, forms)?.pages();
            *n = all.checked_sub(before).ok_or("a form takes programs away")?;
            before = all;
        }
    }
    // TODO(proof #1217): no set is billed below what the card took for the same calls.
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
    use crate::engine::{
        direct_pages::joint::Numbers,
        qwen3::direct::{commands::Profile, graphs, graphs_at, plan_context, program_context, seed_graphs, tests, KV_CHUNK},
    };

    /// The count is never below the pages the card took for the programs it was measured with.
    #[test]
    fn the_count_covers_the_measured_pages_of_the_27b() -> Result<()> {
        for fp8 in [false, true] {
            let (s, d) = tests::model(fp8);
            let gs = graphs(&s, &d);
            let l = Layout::plan(&gs, true)?;
            let b = bill(&gs, &l, |_| true)?;
            let p = Profile { fp8, kv8: false, tall: false, prefix: false, images: false, encoder: None, park: 0, lanes: None, wide: 0, drafter: 0, counted: None, steer: false, observatory: 0 };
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
            let n = pages::Plan::new(&l, slab, &mut Library::unread(), "".as_ref(), None, Forms::all(groups))?.pages();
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
            let sram = Arena::sram(48 << 20)?.backing().subspan(14 << 20, pages::score_sram(l.geom.heads()))?;
            let n = pages::Plan::new(&l, slab, &mut Library::unread(), "".as_ref(), Some(sram), Forms::all(groups))?.pages();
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
        for (form, ctx, kv8) in [(0, 40_960, false), (0, 131_072, false), (1, 131_072, false), (2, 131_072, false), (0, 131_072, true), (1, 131_072, true), (2, 131_072, true)] {
            for (seed, tall) in [(false, false), (false, true), (true, true)] {
                let (form, s, mut d) = forms[form].clone();
                let fp8 = s.fp8_weights;
                plan_context(&mut d, ctx)?;
                let program = program_context(ctx);
                let mut gs = if seed { seed_graphs(&s, program) } else { graphs_at(&s, &d, program) };
                gs.retain(|g| tall || g.0 != 512);
                let l = if seed { Layout::plan_seed_ctx(&gs, true, ctx, kv8)? } else { Layout::plan_ctx(&gs, true, ctx, kv8)? };
                assert_eq!((l.long(), l.tall(), l.context()), (true, tall, ctx));
                let b = bill(&gs, &l, |_| !seed)?;
                let prefix = crate::engine::qwen3::direct::reuse::pages(&l, None)?[0];
                let p = Profile { fp8, kv8, tall, prefix: true, images: false, encoder: None, park: 0, lanes: None, wide: 0, drafter: 0, counted: Some((b, prefix)), steer: false, observatory: 0 };
                let sets = p.for_context(l.paged_groups())?;
                let last = sets.last().ok_or("no set")?;
                eprintln!("8B {ctx} {form} kv8={kv8} seed={seed} tall={tall}: {b:?}, prefix {prefix}, {:.2} GiB, {:?} {:?}", l.bytes as f64 / (1u64 << 30) as f64, last.forms, last.plan.footprint());
                assert!(last.forms.one && last.forms.eight && last.forms.short);
                let all = 0x7f;
                if kv8 {
                    // no shorter views, whose programs read BF16 keys
                    assert_eq!((b.groups, last.coverage.mask(), last.forms.tails.min(4)), ([0; 7], 0, if tall { 4 } else { 0 }));
                } else if fp8 && tall {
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
        let sizes = [(KV_CHUNK, false, false), (KV_CHUNK, true, false), (32_768, false, false), (131_072, false, false), (131_072, true, false), (32_768, false, true), (131_072, true, true)];
        for ((_, s, mut d), (ctx, seed, kv8)) in tests::forms_8b().into_iter().flat_map(|f| sizes.map(|s| (f.clone(), s))) {
            plan_context(&mut d, ctx)?;
            let program = program_context(ctx);
            let gs = if seed { seed_graphs(&s, program) } else { graphs_at(&s, &d, program) };
            let l = if seed { Layout::plan_seed_ctx(&gs, true, ctx, kv8)? } else { Layout::plan_ctx(&gs, true, ctx, kv8)? };
            let mut lib = Library::new();
            let read = count(&gs, &l, |_| !seed, &mut lib, dir.as_ref())?;
            assert_eq!(read, bill(&gs, &l, |_| !seed)?);
            assert!(lib.window_kernels()?.len() <= read.windows, "{ctx}: {} of {}", lib.window_kernels()?.len(), read.windows);
        }
        Ok(())
    }

    /// The 27B takes a DFlash2 drafter through the same programs. Its loads bill the pages and code
    /// windows measured with the DSpine, so those of this drafter must not take more.
    // TODO(proof #1217): a load never bills less command memory than its programs take.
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
        binds_35b(&LOADS_35B, Some(dir.as_ref()))
    }

    /// The same of the operands alone, for the longest loads.
    #[test]
    fn the_sdk_takes_every_program_of_the_35b() -> Result<()> {
        binds_35b(&LOADS_35B[5..], None)
    }

    fn binds_35b(loads: &[(bool, u64, bool)], dir: Option<&Path>) -> Result<()> {
        std::thread::scope(|s| {
            let runs = loads.iter().map(|&(fp8, ctx, drafts)| {
                s.spawn(move || bind_35b(fp8, ctx, drafts, dir).map_err(|e| format!("fp8={fp8} {ctx} drafts={drafts}: {e}")))
            });
            runs.collect::<Vec<_>>().into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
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

    /// The cast, the product and the scale of an FP8 output layer in the programs of one lane: a prompt's
    /// last row, a decode row and the rows a drafter's step verifies, without a drafter and with each one.
    #[test]
    fn an_fp8_output_layer_binds_in_every_step_of_one_lane() -> Result<()> {
        binds_heads(None)
    }

    /// The output matrix of the 27B is on the card once when both it and DSpine run FP8, at one page and at the longest
    /// context: the load is smaller than the one with a BF16 output layer by that layer and the drafter's own codes.
    #[test]
    fn an_fp8_dspine_keeps_no_copy_of_an_fp8_output_layer() -> Result<()> {
        use crate::engine::{lm_head::LmHeadPrecision, qwen3::direct::{engine::Proposals, plan_context, Drafter}};
        let (mut m, dc) = tests::model(true);
        let matrix = m.hidden * m.vocab;
        for ctx in [KV_CHUNK, 262_144] {
            let mut dc = dc.clone();
            plan_context(&mut dc, ctx)?;
            let source = Proposals::Drafter { draft: "d".into(), block: Drafter::DSpine(dc) };
            let mut plan = |head| {
                m.lm_head = head;
                source.layout_observed(&m, ctx, true, false, false, None).map(|p| p.1)
            };
            let (bf16, fp8) = (plan(LmHeadPrecision::Bf16)?, plan(LmHeadPrecision::Fp8)?);
            eprintln!("27B, DSpine, {ctx}: {} bytes with a BF16 output layer, {} with an FP8 one", bf16.bytes, fp8.bytes);
            let copies: u64 = fp8.fields.iter().filter(|(_, f)| f.bytes >= matrix && f.offset < fp8.weight_bytes).map(|(_, f)| f.bytes).sum();
            // (the embedding table and the output matrix)
            assert_eq!(copies, 3 * matrix);
            assert!(bf16.bytes - fp8.bytes > 2 * matrix - (24 << 20), "{} and {}", bf16.bytes, fp8.bytes);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Direct objects in GAUDIUM_KERNELS, no card"]
    fn an_fp8_output_layer_binds_with_built_kernels() -> Result<()> {
        binds_heads(Some(Path::new(&std::env::var("GAUDIUM_KERNELS")?)))
    }

    fn binds_heads(built: Option<&Path>) -> Result<()> {
        use crate::engine::{lm_head::{LmHeadPrecision, CAST_CS, CAST_SA, FP8_NAME, FP8_SCALE}, qwen3::direct::{engine::Proposals, Drafter}};
        let dir = built.unwrap_or(Path::new(""));
        let (small, mut dspine) = tests::model_8b_in(true);
        let mut dspine16 = tests::model_8b_in(false).1;
        let ctx = 8192;
        crate::engine::qwen3::direct::plan_context(&mut dspine, ctx)?;
        crate::engine::qwen3::direct::plan_context(&mut dspine16, ctx)?;
        for (mut m, block) in [
            (small.clone(), Some(Drafter::DSpine(dspine))),
            (small, Some(Drafter::DSpine(dspine16))),
            (tests::model(true).0, Some(tests::dflash2_27b(ctx))),
            (tests::model_35b(true), Some(tests::dflash2_35b(ctx))),
        ] {
            for source in std::iter::once(Proposals::Plain).chain(block.map(|block| Proposals::Drafter { draft: "d".into(), block })) {
                let drafts = matches!(source, Proposals::Drafter { .. });
                // (an FP8 DSpine reads the output layer, a BF16 one scores its candidates from BF16 rows of its own)
                let spine = match &source { Proposals::Drafter { block: Drafter::DSpine(dc), .. } => Some(dc.fp8), _ => None };
                m.lm_head = LmHeadPrecision::Bf16;
                let before = source.layout_observed(&m, ctx, true, false, false, None)?.1;
                m.lm_head = LmHeadPrecision::Fp8;
                let (gs, l) = source.layout_observed(&m, ctx, true, false, false, None)?;
                assert!(!l.fields.contains_key("W_lm"));
                assert_eq!(l.fields[FP8_NAME].bytes, m.hidden * m.vocab);
                assert_eq!(l.fields[FP8_SCALE].bytes, 4 * m.vocab);
                assert_eq!(l.fields[&crate::engine::direct_fp8::table_name(FP8_NAME)].bytes, 2 * m.vocab);
                assert_eq!((l.fields[CAST_CS].bytes, l.fields[CAST_SA].bytes), (4, 4));
                let own = l.fields.get("ds_W_lm").map_or(0, |f| f.bytes);
                assert_eq!(own, if spine == Some(false) { 2 * m.hidden * m.vocab } else { 0 });
                assert_eq!(before.fields.contains_key("ds_W_lmd_f8"), spine == Some(true));
                assert!(!l.fields.keys().any(|k| k.starts_with("ds_W_lmd")));
                if spine == Some(true) {
                    // (the matrix once, and a channel table for the drafter's own cast: neither copy)
                    assert_eq!(l.fields["#table.ds_D5_xin_sa.W_lm8"].bytes, 2 * m.vocab);
                    assert!(l.bytes < before.bytes - 2 * m.hidden * m.vocab + (24 << 20), "{} of {}", l.bytes, before.bytes);
                }
                // (half the matrix goes; the scales, the cast rows and the f32 scores of the widest step come)
                assert!(l.bytes - own < before.bytes - m.hidden * m.vocab + (24 << 20), "{} of {}", l.bytes, before.bytes);
                let mut lib = if built.is_some() { Library::new() } else { Library::unread() };
                let routes = Arena::hbm(0x1001_60f0_0000_0000, super::super::ROUTE_ARENA)?.backing();
                lib.route_into(experts::Routes::new(routes));
                let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
                let (mut seen, mut short) = (vec![], 0);
                for (t, g) in gs.iter().filter(|(t, _)| [1, 8, 16, 64].contains(t)) {
                    let parts = lower(g, l.bind(slab, *t, false)?, &mut lib, dir, false)?;
                    if *t == 1 {
                        let head = parts.last().ok_or("no output layer")?;
                        assert_eq!(head.name, "h_final_lmcast");
                        assert!(matches!(head.calls[..], [Call::Cast(..), Call::Project(..), ..]));
                    }
                    // (programs that route experts have a test of their own: their command pages are counted otherwise)
                    let parts: Vec<_> = parts.into_iter().filter(|p| p.routed() == 0).collect();
                    host::exact(&lib, &parts, &[slab, routes])?;
                    // (the proposals of a block over the short list, from the head the drafter reads)
                    if drafts && !l.seed && matches!(*t, 8 | 16) {
                        let views = Views { shortlist: true, ..l.bind(slab, *t, false)? };
                        let parts = lower(g, views, &mut lib, dir, false)?;
                        assert!(parts.last().is_some_and(|p| p.is_readout()));
                        host::exact(&lib, &parts.into_iter().filter(|p| p.routed() == 0).collect::<Vec<_>>(), &[slab, routes])?;
                        short += 1;
                    }
                    seen.push(*t);
                }
                eprintln!("{} channels, drafts={drafts}, {seen:?} rows: {} -> {} bytes", m.hidden, before.bytes, l.bytes);
                assert!(seen.contains(&1) && seen.contains(&64) && (!drafts || seen.contains(&8)));
                assert!(!drafts || l.seed || short > 0);
            }
        }
        Ok(())
    }

    fn bind_35b(fp8: bool, ctx: u64, drafts: bool, dir: Option<&Path>) -> Result<()> {
        bind_routed(tests::model_35b(fp8), ctx, drafts, dir)
    }

    /// A model with rows behind its vocabulary (MiniCPM-o 5.5, of the 35B's sizes) binds as the 35B
    /// does. Its programs are the 35B's but for the pick of the best score, which reads the tokens'
    /// scores of each row alone, and it has no sampler and no lists of scores on the card.
    #[test]
    fn the_sdk_takes_every_program_of_a_vocabulary_of_no_whole_blocks() -> Result<()> {
        binds_no_whole_blocks(&[(false, 262_144), (true, KV_CHUNK)], None)
    }

    #[test]
    #[ignore = "requires the pinned Direct objects in GAUDIUM_KERNELS, no card"]
    fn a_vocabulary_of_no_whole_blocks_binds_with_the_built_kernels() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        binds_no_whole_blocks(&[(false, KV_CHUNK), (true, KV_CHUNK), (false, 262_144), (true, 262_144)], Some(dir.as_ref()))
    }

    fn binds_no_whole_blocks(loads: &[(bool, u64)], dir: Option<&Path>) -> Result<()> {
        std::thread::scope(|s| {
            let runs = loads.iter().map(|&(fp8, ctx)| {
                s.spawn(move || {
                    let model = crate::model_spec::ModelSpec { fp8_weights: fp8, ..tests::model_minicpm_o() };
                    assert!(model.tokens < model.vocab);
                    bind_routed(model, ctx, false, dir).map_err(|e| format!("fp8={fp8} {ctx}: {e}"))
                })
            });
            runs.collect::<Vec<_>>().into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    fn bind_routed(model: crate::model_spec::ModelSpec, ctx: u64, drafts: bool, dir: Option<&Path>) -> Result<()> {
        use g2cf_exec::{packets::dag::Dag, tpc::KERNEL_BYTES};
        let fp8 = model.fp8_weights;
        let tokens = (model.tokens < model.vocab).then_some(model.tokens);
        let (gs, l) = tests::load_routed(model, ctx, drafts)?;
        // every program that scores tokens picks among the model's tokens, and reads the scores no other way
        let picks = |g: &GraphBuilder| g.node_io_views().iter().filter(|n| n.inputs.iter().any(|i| i.name == "logits")).map(|n| crate::engine::lm_head::first_scores(g.node_params(n.name))).collect::<Vec<_>>();
        let scores = |g: &GraphBuilder| g.node_io_views().iter().any(|n| n.outputs.iter().any(|o| o.name == "logits"));
        assert!(gs.iter().any(|(_, g)| scores(g)));
        for (t, g) in gs.iter().filter(|(_, g)| scores(g)) {
            assert_eq!(picks(g), [tokens], "T{t}");
        }
        assert_eq!((l.tail(), l.tokens() as u64), (tokens.is_some(), tokens.unwrap_or(l.geom.vocab)));
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let routes = Arena::hbm(0x1001_60f0_0000_0000, super::super::ROUTE_ARENA)?.backing();
        let text = Arena::hbm(0x1001_60f8_0000_0000, 1024 * KERNEL_BYTES)?.backing();
        let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20)?.backing();
        let mut lib = if dir.is_some() { Library::new() } else { Library::unread() };
        let dir = dir.unwrap_or(Path::new(""));
        lib.route_into(experts::Routes::new(routes));
        let mut parts = vec![];
        for (t, g) in &gs {
            if *t <= 16 && !l.tail() {
                parts.extend(lower(&sampler::graph(*t, l.geom.vocab), l.bind(slab, *t, false)?, &mut lib, dir, false)?);
                parts.extend(lower(&sampler::lists(*t, l.geom.vocab), l.bind(slab, *t, false)?, &mut lib, dir, false)?);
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
        let paged = if l.long() { Some(pages::Plan::new(&l, slab, &mut lib, dir, None, Forms::all(l.paged_groups()))?) } else { None };
        if whole::applies(&l) {
            let steps = whole::Steps::plan(&steps_35b(&gs, drafts), &l, slab, None, &mut lib, dir, Tables::default(), &[])?;
            assert_eq!(steps.forms[0].steps.len(), 1 + usize::from(drafts));
            parts.extend(steps.forms.into_iter().flat_map(|f| f.steps).flat_map(|s| s.1).flatten());
        }
        // the bill has a code window for every kernel of these programs
        let texts: BTreeSet<_> = lib.texts.programs.iter().map(|p| p.spec.text_sha384).chain(lib.texts.pinned.iter().map(|p| p.0.spec.text_sha384)).collect();
        let (billed, own) = (bill(&gs, &l, |t| !drafts || t == 8)?.windows, texts.len() + lib.casts.len());
        if own > billed {
            return Err(format!("{own} kernels in {billed} billed windows").into());
        }
        let parts: Vec<&Section> = parts.iter().chain(paged.iter().flat_map(|p| p.sections()).map(|(_, s)| s)).collect();
        let check = |parts: &[&Section]| -> Result<(usize, usize)> {
            let host = host::Host::new(&lib, &[slab, routes], text, commands)?;
            let (mut routed, mut most) = (0, 0);
            for p in parts {
                // (the pipeline of routed programs has neither scratch written twice nor batched products)
                let batched = p.calls.iter().any(|c| matches!(c, Call::Project(Operation::DenseF32(_))));
                if p.routed() > 0 && (batched || !p.reuse.is_empty()) {
                    return Err(format!("{} beside routed experts: batched {batched}, {} rewritten", p.name, p.reuse.len()).into());
                }
                let nodes = host.check(p)?;
                assert_eq!(nodes.len(), p.len());
                if p.routed() > 0 {
                    routed += 1;
                    assert!(host::Host::routes_in_place(&nodes), "{} of {ctx}, fp8={fp8}", p.name);
                } else {
                    let n = Dag::tiled_window_pages(&nodes, &p.reuse, 128).map_err(|e| format!("{}: {e}", p.name))?;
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
        eprintln!("fp8={fp8} {ctx} drafts={drafts}: {routed} routed programs, at most {most} command pages in another");
        assert!(routed > 100, "{routed}");
        Ok(())
    }

    /// The SDK takes the whole steps of every kind of load: it finds a writer before each read, and no
    /// byte written twice. (A session prepares them by the same checks, so what fails here would
    /// refuse a load.)
    #[test]
    fn the_sdk_takes_every_whole_step() -> Result<()> {
        whole_steps(None, |all| [1, 2, all / 16].into_iter().filter(|n| *n > 0).collect())
    }

    /// What the SDK takes for the whole steps of each kind of load, by rows and pages of keys, beside
    /// what they are counted for.
    #[test]
    #[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
    fn the_pages_of_whole_steps() -> Result<()> {
        whole_steps(Some(Path::new(&std::env::var("GAUDIUM_KERNELS")?)), |all| vec![1, 2, all / 4, all])
    }

    /// Every whole step over `reaches(all)` pages, with the kernels of `dir` or none.
    fn whole_steps(dir: Option<&Path>, reaches: fn(u32) -> Vec<u32>) -> Result<()> {
        use crate::decisions::KvDtype;
        let of = |kv8: bool, (mut s, d): (crate::model_spec::ModelSpec, crate::engine::qwen3::spec::dspine::DSpineCfg)| {
            s.kv_dtype = if kv8 { KvDtype::KvFp8 } else { KvDtype::KvBf16 };
            (s, d)
        };
        let small = |fp8: bool| tests::forms_8b().into_iter().find(|f| f.1.fp8_weights == fp8).map(|(_, s, d)| (s, d)).unwrap();
        let wide = |(mut s, d): (crate::model_spec::ModelSpec, _)| {
            s.bf16_values = true;
            (s, d)
        };
        let loads = [
            ("8B BF16", 131_072, of(false, small(false))),
            ("8B FP8", 131_072, of(false, small(true))),
            ("8B FP8, FP8 K/V", 131_072, of(true, small(true))),
            ("27B BF16", 262_144, of(false, tests::model(false))),
            ("27B FP8", 262_144, of(false, tests::model(true))),
            ("27B FP8, FP8 K/V", 262_144, of(true, tests::model(true))),
            ("8B FP8, BF16 values", 131_072, wide(of(false, small(true)))),
            ("27B FP8, BF16 values", 262_144, wide(of(false, tests::model(true)))),
        ];
        std::thread::scope(|all| {
            let runs = loads.map(|(name, ctx, (s, d))| {
                all.spawn(move || pages_of_steps(name, ctx, &s, d, dir, reaches).map_err(|e| format!("{name}: {e}")))
            });
            runs.into_iter().try_for_each(|r| r.join().map_err(|_| "a load panicked".to_owned())?)
        })?;
        Ok(())
    }

    fn pages_of_steps(name: &str, ctx: u64, s: &crate::model_spec::ModelSpec, mut d: crate::engine::qwen3::spec::dspine::DSpineCfg, dir: Option<&Path>, reaches: fn(u32) -> Vec<u32>) -> Result<()> {
        plan_context(&mut d, ctx)?;
        let gs = graphs_at(s, &d, program_context(ctx));
        let l = Layout::plan_ctx(&gs, true, ctx, s)?;
        assert_eq!(l.numbers() == Numbers::Values8, crate::engine::qwen3::direct::fp8_values(s));
        assert_eq!(l.kv8(), s.kv_dtype == crate::decisions::KvDtype::KvFp8);
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let sram = Arena::sram(48 << 20)?.backing();
        let all = u32::try_from(l.kv_rows() / KV_CHUNK)?;
        for (t, g) in gs.iter().filter(|(t, _)| *t <= 16) {
            for n in reaches(all) {
                let mut lib = if dir.is_some() { Library::new() } else { Library::unread() };
                let mut have: Vec<Section> = vec![];
                for odd in [false, true] {
                    let v = Views { whole: Some(pages::Reach::pages(n)?), slots: Some(sram.subspan(14 << 20, pages::score_sram(l.geom.heads()))?), ..l.bind(slab, *t, odd)? };
                    for p in lower(g, v, &mut lib, dir.unwrap_or(Path::new("")), false)? {
                        if p.name.starts_with("step ") && !have.iter().any(|q| q.identical(&p)) {
                            have.push(p);
                        }
                    }
                }
                assert!(!have.is_empty(), "no step of {t} rows over {n} pages");
                let start = std::time::Instant::now();
                let [nodes, exact] = host::exact(&lib, &have, &[slab, sram]).map_err(|e| format!("{t} rows over {n} pages: {e}"))?;
                let counted: usize = have.iter().map(Section::pages).sum();
                eprintln!("{name}: {t} rows over {n} pages: {} programs, {nodes} nodes, {exact} command pages, {counted} counted, {:.1} s", have.len(), start.elapsed().as_secs_f64());
            }
        }
        Ok(())
    }

    /// The command pages of the whole steps of one lane, of either side of the convolution's rows, in the order a load
    /// prepares them, and what programs that name a side take: nothing, since one serves both.
    /// (A kernel that looks up tables is counted with another text here, and its launches then take more pages than on
    /// the card: about 150 a step of the 27B, the same for both sides and every number of pages.)
    #[test]
    #[ignore = "requires the pinned Direct objects in GAUDIUM_KERNELS, no card"]
    fn the_pages_a_second_side_takes() -> Result<()> {
        use crate::decisions::KvDtype;
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let of_27b = |kv8: bool, values: bool, drafts: bool| -> Result<(Vec<(u32, GraphBuilder)>, Layout)> {
            let (mut s, mut d) = tests::model(true);
            (s.kv_dtype, s.bf16_values) = (if kv8 { KvDtype::KvFp8 } else { KvDtype::KvBf16 }, values);
            plan_context(&mut d, 262_144)?;
            let gs = if drafts { graphs_at(&s, &d, program_context(262_144)) } else { crate::engine::qwen3::direct::seed_graphs(&s, program_context(262_144)) };
            let l = if drafts { Layout::plan_ctx(&gs, true, 262_144, &s)? } else { Layout::plan_seed_ctx(&gs, true, 262_144, &s)? };
            Ok((gs, l))
        };
        let count = |name: &str, gs: &[(u32, GraphBuilder)], l: &Layout, widths: &[u32]| -> Result<()> {
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let sram = Arena::sram(48 << 20)?.backing();
            let table = Arena::hbm((slab.address() + slab.bytes()).next_multiple_of(256 << 20), 512 << 10)?.backing();
            let routes = Arena::hbm(table.address() + table.bytes(), super::super::ROUTE_ARENA)?.backing();
            let text = Arena::hbm(0x1001_60f8_0000_0000, 1024 * g2cf_exec::tpc::KERNEL_BYTES)?.backing();
            let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20)?.backing();
            let all = u32::try_from(l.kv_rows() / KV_CHUNK)?;
            let steps: Vec<(u32, u32)> = widths.iter().flat_map(|&t| crate::engine::direct_spare::sizes(all).into_iter().map(move |n| (t, n))).collect();
            let one = |(t, n): (u32, u32)| -> Result<String> {
                let g = &gs.iter().find(|(w, _)| *w == t).ok_or("no graph")?.1;
                let mut lib = Library::new();
                lib.route_into(experts::Routes::new(routes));
                let mut sides = vec![];
                for odd in [false, true] {
                    let slots = if l.geom.experts > 0 { None } else { Some(sram.subspan(14 << 20, pages::score_sram(l.geom.heads()))?) };
                    let mut parts = lower(g, Views { whole: Some(pages::Reach::pages(n)?), slots, ..l.bind(slab, t, odd)? }, &mut lib, Path::new(&dir), false)?;
                    if t > 1 {
                        parts.pop();
                    }
                    sides.push(parts);
                }
                let host = host::Host::new(&lib, &[slab, sram, routes], text, commands)?;
                let taken = |p: &Section| -> Result<usize> {
                    let nodes = host.check(p)?;
                    if p.routed() > 0 { host.encoded(&nodes, table) } else { Ok(g2cf_exec::packets::dag::Dag::tiled_window_pages(&nodes, &p.reuse, 128)?) }
                };
                let [mut each, mut apart] = [[0; 2]; 2];
                for side in 0..2 {
                    for p in &sides[side] {
                        let n = taken(p)?;
                        each[side] += n;
                        // (a program that names no side is there twice as well: a load prepares both lists)
                        apart[side] += if sides[1 - side].iter().any(|q| q.identical(p)) { 0 } else { n };
                    }
                }
                if apart != [0; 2] {
                    return Err(format!("programs of {apart:?} pages name a side").into());
                }
                Ok(format!("SIDES {name}: {t} rows over {n} pages: {} and {} command pages, {} and {} in programs that name a side", each[0], each[1], apart[0], apart[1]))
            };
            const THREADS: usize = 5;
            std::thread::scope(|s| {
                let runs: Vec<_> = (0..THREADS).map(|i| {
                    let (own, one) = (steps.iter().skip(i).step_by(THREADS), &one);
                    s.spawn(move || own.map(|&x| one(x).map_err(|e| format!("{x:?}: {e}"))).collect::<std::result::Result<Vec<_>, _>>())
                }).collect();
                for r in runs {
                    r.join().map_err(|_| "a count panicked".to_owned())??.iter().for_each(|line| eprintln!("{line}"));
                }
                Ok(())
            })
        };
        for (name, kv8, values, drafts) in [("27B FP8, BF16 K/V, drafts", false, true, true), ("27B FP8, FP8 values, drafts", false, false, true), ("27B FP8, FP8 K/V, drafts", true, false, true), ("27B FP8, FP8 values", false, false, false)] {
            let (gs, l) = of_27b(kv8, values, drafts)?;
            eprintln!("ORDER {name}: {:?}", l.numbers());
            count(name, &gs, &l, if drafts { &[16, 8, 1] } else { &[1] })?;
        }
        for (name, drafts) in [("35B FP8, drafts", true), ("35B FP8", false)] {
            let (gs, l) = tests::load_35b(true, 262_144, drafts)?;
            eprintln!("ORDER {name}: {:?}", l.numbers());
            count(name, &gs, &l, if drafts { &[8, 1] } else { &[1] })?;
        }
        Ok(())
    }

    /// A load that embeds the texts of an 8B has prompt programs alone, in every width at every
    /// context, and they fit the command arena with every optional set.
    fn embedding(ctx: u64, fp8: bool, lib: &mut Library, dir: &Path) -> Result<()> {
        use crate::engine::qwen3::direct::{engine::Proposals, layout::{Layout, Local, PACK_BOUNDS, PACK_POS}, runtime};
        let s = crate::model_spec::ModelSpec { fp8_weights: fp8, ..tests::model_8b().0 };
        let (gs, l) = Proposals::Embed { deep: 0 }.layout(&s, ctx, false, true)?;
        assert_eq!(gs.iter().map(|g| g.0).collect::<Vec<_>>(), [64, 128, 256, 512]);
        assert_eq!((l.packs(), l.seed, l.tall(), l.context()), (true, true, ctx > KV_CHUNK, ctx));
        // long texts of FP8 weights are read as a generating load reads its prompts
        assert_eq!(l.numbers(), if fp8 { Numbers::Values8 } else { Numbers::Bf16 }, "{:?}", l.geom.heads());
        for absent in ["W_lm", "logits", "tokens", "samp_f"] {
            assert!(!l.fields.contains_key(absent), "{absent}");
        }
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let mut sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
        let area = sram.persistent(Local::bytes(fp8, l.half_attention()), 128)?;
        let bank = Local::new(area, fp8, l.half_attention(), &l.geom)?;
        for (t, g) in &gs {
            // (as a load runs them: the wide tiles of a long layout keep the inputs of their products in SRAM)
            let local = (l.long() && *t >= 256).then(|| bank.rows(*t)).transpose()?;
            let v = Views { attention: Attention::Early, packed: true, local, ..l.bind(slab, *t, false)? };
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
            // (the bounds: once for every two of the eight K/V heads)
            assert_eq!(reads, [l.geom.layers, 4 * l.geom.layers, 0], "T{t}");
            // the SDK takes the program: no page is written twice in one
            host::exact(lib, &parts, &[slab, area]).map_err(|e| format!("T{t} of packed texts: {e}"))?;
            for bad in [Views { attention: Attention::Full, local: None, ..v }, Views { pair: true, ..v }] {
                assert!(lower(g, bad, lib, dir, false).is_err());
            }
        }
        let b = count(&gs, &l, |_| false, lib, dir)?;
        let p = Profile { fp8, kv8: false, tall: l.tall(), prefix: false, images: false, encoder: None, park: 0, lanes: None, wide: 0, drafter: 0, counted: Some((b, 0)), steer: false, observatory: 0 };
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
            let mut sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
            let bank = sram.persistent(Local::bytes(s.fp8_weights, l.half_attention()), 128)?;
            let bank = Local::new(bank, s.fp8_weights, l.half_attention(), &l.geom)?;
            for (t, g) in gs.iter().filter(|(t, _)| matches!(t, 256 | 512)) {
                let v = Views { local: Some(bank.rows(*t)?), ..l.bind(slab, *t, false)? };
                lower(g, v, &mut Library::unread(), "".as_ref(), false).map_err(|e| format!("{form} T{t}: {e}"))?;
            }
        }
        Ok(())
    }

    /// FP8 weights over BF16 keys and values, which `--kv-cache bf16` asks for: the attention has
    /// the numbers of BF16 weights, tiles run one at a time, the V caches take twice the memory, and the counted programs fit the command arena at every context.
    #[test]
    fn fp8_weights_run_over_bf16_values_when_asked() -> Result<()> {
        use crate::engine::qwen3::direct::{commands, engine::Proposals, fp8_values, Drafter};
        let small = tests::forms_8b().into_iter().nth(1).map(|(_, s, d)| (s, d)).ok_or("no FP8 form")?;
        let of = |name: &str, (s, mut d): (crate::model_spec::ModelSpec, crate::engine::qwen3::spec::dspine::DSpineCfg), ctx: u64, asked: bool| -> Result<Layout> {
            let s = crate::model_spec::ModelSpec { bf16_values: asked, ..s };
            plan_context(&mut d, ctx)?;
            let source = Proposals::Drafter { draft: "draft".into(), block: Drafter::DSpine(d) };
            let (_, l) = source.layout_observed(&s, ctx, true, true, false, None)?;
            assert_eq!((l.numbers(), l.half_attention()), if asked { (Numbers::Bf16, false) } else { (Numbers::Values8, true) }, "{name}");
            assert_eq!(l.numbers() == Numbers::Values8, fp8_values(&s), "{name}");
            assert_eq!(l.bill.is_some(), asked || !commands::measured(&s), "{name}");
            if asked {
                assert!(!l.paired(), "{name}");
                let prefix = crate::engine::qwen3::direct::reuse::pages(&l, None)?[0];
                let p = Profile { fp8: true, kv8: false, tall: l.tall(), prefix: true, images: false, encoder: None, park: 0, lanes: None, wide: 0, drafter: 0, steer: false, counted: l.bill.map(|b| (b, prefix)), observatory: 0 };
                let sets = p.for_context(l.paged_groups())?;
                let last = sets.last().ok_or("no set")?;
                eprintln!("{name} {ctx}: {:?}, {:?} {:03x} {:?}", l.bill, last.forms, last.coverage.mask(), last.plan.footprint());
                assert!(ctx <= KV_CHUNK || last.forms.one && last.forms.eight && last.forms.short, "{name} {ctx}");
            }
            Ok(l)
        };
        for (name, load, contexts) in [("8B", small, vec![KV_CHUNK, 40_960, 131_072]), ("27B", tests::model(true), vec![KV_CHUNK, 65_536, 131_072, 262_144])] {
            for ctx in contexts {
                let (usual, asked) = (of(name, load.clone(), ctx, false)?, of(name, load.clone(), ctx, true)?);
                if ctx > KV_CHUNK {
                    // (two bytes an element of the values instead of one)
                    let values = usual.geom.attention.len() as u64 * usual.kv_rows() * usual.kv_row()[1];
                    assert_eq!(asked.kv_bytes, usual.kv_bytes + values, "{name} {ctx}");
                }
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
            let b = bill(&gs, &l, |_| !seed)?;
            eprintln!("8B {form} seed={seed}: {b:?}, {} HBM", l.bytes);
            let p = Profile { fp8, kv8: false, tall: false, prefix: true, images: false, encoder: None, park: 0, lanes: None, wide: 0, drafter: 0, counted: Some((b, 200)), steer: false, observatory: 0 };
            assert_eq!(p.choices()?.last().ok_or("no set")?.coverage.mask(), 0x7f);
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
        // no pairs of 512-row tiles
        assert_eq!((l.paired(), l.half_attention()), (false, fp8));
        assert_eq!(l.numbers(), if fp8 { Numbers::Values8 } else { Numbers::Bf16 });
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
            let p = Profile { fp8, kv8: false, tall: l.tall(), prefix: true, images: false, encoder: None, park: 0, lanes: None, wide: 0, drafter: 0, counted: Some((b, prefix)), steer: false, observatory: 0 };
            let sets = p.for_context(l.paged_groups());
            eprintln!("35B fp8={fp8} {ctx} drafts={drafts} verifies={verifies}: {b:?}, {:?}", sets.as_ref().map(|s| s.last().map(|c| (c.coverage.mask(), c.forms, c.plan.footprint()))));
            assert!(!sets?.is_empty());
            let [runs, own] = tables_35b(&gs, &l, widths)?;
            // TODO(proof #1217): the run tables of the programs a load prepares fit the
            // SDK's pool, and past the first page leave room for whole steps.
            assert!(runs <= tables::POOL && (!l.long() || runs - own <= tables::POOL / 2), "{runs} runs in tables, {own} of steps");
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
                let (mut most, before) = (0, tables.taken());
                for odd in [false, true] {
                    for p in &lower(g, Views { attention: view, ..l.bind(slab, *t, odd)? }, &mut lib, "".as_ref(), false)? {
                        most = most.max(tables::runs(p)?.len());
                        tables.add(p)?;
                    }
                }
                let new = tables.taken() - before;
                if view == Attention::Full && *t <= 16 {
                    own += new;
                }
                line += &format!("; {view:?} T{t}: {new} new runs, at most {most} in a table");
            }
        }
        eprintln!("tables 35B {} drafter layers {}: {} runs, route words {}{line}", l.context(), l.geom.draft_layers, tables.taken(), lib.routes.taken());
        Ok([tables.taken(), own])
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
        let all = (l.kv_rows() / KV_CHUNK) as u32;
        for used in [0, 4096, 6144, 7168, 7680, 7936, tables::POOL] {
            let mut tables = Tables::default();
            tables.fill(used);
            let steps = whole::Steps::plan(&graphs, &l, slab, None, &mut lib, "".as_ref(), tables.clone(), alone.values().flatten())?;
            let have: Vec<_> = steps.forms.iter().map(|f| (f.pages, f.steps.iter().map(|s| s.0).collect::<Vec<_>>())).collect();
            // the first form has every width, the others one each, and what is not there is named
            let widest = have.first().is_some_and(|f| f.0 == all);
            assert!(!widest || have[0].1 == graphs.iter().map(|g| g.0).collect::<Vec<_>>(), "{have:?}");
            assert!(have.iter().skip(1).all(|f| f.0 < all && f.1.len() == 1), "{have:?}");
            let sizes = crate::engine::direct_spare::sizes(all).len();
            assert_eq!(steps.left.is_empty(), have.len() == 1 + graphs.len() * (sizes - 1), "{have:?}");
            let (mut sum, mut most) = (tables.clone(), 0);
            for f in &steps.forms {
                let before = sum.taken();
                assert!(sum.fit(f.steps.iter().flat_map(|s| &s.1).flatten())?);
                most = most.max(sum.taken() - before);
                for (t, both) in &f.steps {
                    for (odd, parts) in [false, true].into_iter().zip(both) {
                        // one program for the target, and the last ones of the separate steps
                        let same = &alone[&(*t, odd)];
                        assert_eq!(parts.len(), if *t == 1 { 2 } else { 3 }, "T{t}");
                        assert!(parts[1..].iter().rev().zip(same.iter().rev()).all(|(a, b)| a.identical(b)), "T{t}");
                    }
                }
            }
            // what was left out had no room, and an empty pool holds them all
            let free = tables::POOL - sum.taken();
            assert!(steps.left.is_empty() || !widest || free < most, "{have:?}: {free} runs free, {most} in the largest");
            assert!(widest || have.is_empty() && used > tables::POOL - 1024, "{have:?} in {used}");
            assert!(used > 0 || steps.left.is_empty(), "{have:?}");
            eprintln!("35B fp8={fp8} {ctx} drafts={drafts}: whole steps {have:?} beside {used} runs, {free} free, {}; route words {}", steps.left, lib.routes.taken());
        }
        Ok(())
    }
}

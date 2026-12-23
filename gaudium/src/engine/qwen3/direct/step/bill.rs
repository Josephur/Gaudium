//! The command memory of a one-page load, counted from its own programs: lowered as the load
//! lowers them, without a kernel object or a card, at the SDK's bound of each call. The sizes the
//! command sets were measured for keep their measured pages (`commands::measured`).
use super::super::commands::{Attention, Group};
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
                Call::Cast(..) | Call::Kernel(..) => 3,
            })
            .sum()
    }
}

/// The bill of the programs `gs` of a layout of one K/V page. `verifies`: the verify widths the
/// load runs.
// TODO(rusty-bends-overhaul): every program `runtime::run` prepares from these graphs is in
// `required` or in its own group.
pub(in super::super) fn bill(gs: &[(u32, GraphBuilder)], l: &Layout, verifies: impl Fn(u32) -> bool) -> Result<Bill> {
    let mut lib = Library::new();
    lib.texts.unread = true;
    count(gs, l, verifies, &mut lib, Path::new(""))
}

fn count(gs: &[(u32, GraphBuilder)], l: &Layout, verifies: impl Fn(u32) -> bool, lib: &mut Library, dir: &Path) -> Result<Bill> {
    if l.long() {
        return Err("the pages of a long context are not counted yet".into());
    }
    let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
    let native = match l.recurrence_bytes() {
        0 => None,
        n => Some(Arena::hbm(slab.address() + l.bytes.next_multiple_of(1 << 21), n)?.backing()),
    };
    let mut out = Bill { required: 0, groups: [0; 8], windows: 0 };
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
                let pages = fresh(parts);
                *group.map_or(&mut out.required, |g| &mut out.groups[g as usize]) += pages;
                if native.is_some() && matches!(t, 128 | 256) && view == Attention::Early && !odd {
                    out.required += fresh(lower(g, Views { native, ..v }, lib, dir, false)?);
                }
            }
        }
        if t as usize == stagger::ROWS {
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
    // TODO(rusty-bends-overhaul): no set is billed below what the card took for the same calls.
    for n in std::iter::once(&mut out.required).chain(&mut out.groups) {
        *n = n.div_ceil(SHARE);
    }
    let texts: BTreeSet<_> = lib.texts.programs.iter().map(|p| p.spec.text_sha384).collect();
    out.windows = texts.len() + lib.casts.len();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen3::direct::{commands::Profile, graphs, seed_graphs, tests, KV_CHUNK};

    /// The count is never below the pages the card took for the programs it was measured with.
    #[test]
    fn the_count_covers_the_measured_pages_of_the_27b() -> Result<()> {
        for fp8 in [false, true] {
            let (s, d) = tests::model(fp8);
            let gs = graphs(&s, &d);
            let l = Layout::plan(&gs, true)?;
            let b = bill(&gs, &l, |_| true)?;
            let p = Profile { fp8, kv8: false, tall: false, prefix: false, images: false, encoder: None, park: 0, counted: None };
            eprintln!("27B fp8={fp8}: {b:?} for {:?}", p.required_pages());
            let [required, groups @ ..] = p.required_pages();
            for (count, measured) in [b.required].iter().chain(&b.groups).zip([required].iter().chain(&groups)) {
                assert!(count >= measured && *count <= measured + measured / 2, "{count} for {measured}");
            }
        }
        Ok(())
    }

    /// The kernels as built carry the texts the 8B's programs name, in the windows billed.
    #[test]
    #[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
    fn the_8b_lowers_with_the_built_kernels() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let (s, d) = tests::model_8b();
        for (gs, seed) in [(graphs(&s, &d), false), (seed_graphs(&s, KV_CHUNK), true)] {
            let l = if seed { Layout::plan_seed_ctx(&gs, true, KV_CHUNK, false)? } else { Layout::plan(&gs, true)? };
            let mut lib = Library::new();
            let read = count(&gs, &l, |_| !seed, &mut lib, dir.as_ref())?;
            assert_eq!(read, bill(&gs, &l, |_| !seed)?);
            assert!(lib.window_kernels()?.len() <= read.windows, "{} of {}", lib.window_kernels()?.len(), read.windows);
        }
        Ok(())
    }

    /// The 8B's programs lower with and without its drafter, and fit the command arena.
    #[test]
    fn the_programs_of_the_8b_are_counted() -> Result<()> {
        let (s, d) = tests::model_8b();
        for (gs, seed) in [(graphs(&s, &d), false), (seed_graphs(&s, KV_CHUNK), true)] {
            let l = if seed { Layout::plan_seed_ctx(&gs, true, KV_CHUNK, false)? } else { Layout::plan(&gs, true)? };
            assert_eq!(l.recurrence_bytes(), 0);
            let b = bill(&gs, &l, |_| !seed)?;
            eprintln!("8B seed={seed}: {b:?}, {} HBM", l.bytes);
            let p = Profile { fp8: false, kv8: false, tall: false, prefix: true, images: false, encoder: None, park: 0, counted: Some((b, 200)) };
            assert_eq!(p.choices()?.last().ok_or("no set")?.coverage.mask(), 0xff & !(1 << Group::Tail2K as u16));
        }
        Ok(())
    }
}

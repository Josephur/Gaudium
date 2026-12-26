//! Kernels that run one behind the other share an instruction window, so a core fetches the code of all of
//! them once (about a microsecond each time). Every family packs the kernels it stages here, by the order in
//! which its programs launch them; the SDK then leaves out a fetch wherever the cores still hold the window.
//!
//! A kernel may lie at any place of a window: `Kernel::elf` refuses text with relocations, the SDK keeps one
//! with an absolute jump by itself, and every kernel ends with a halt
//! (`every_built_kernel_can_share_a_window` looks at all of them).
use crate::engine::direct_abi::worker_count;
use g2cf_exec::{
    runtime::dag::{DagSession, StagedKernel},
    tpc::{Authenticated, IndexSpace, KernelWindow, WindowPacking},
};
use std::{borrow::Borrow, collections::{btree_map::Entry, BTreeMap}};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The digest of a kernel's text, as its pin names it.
pub(crate) type Text = [u8; 48];

/// The launches of one or more programs in their order, each with the cores it takes.
#[derive(Default)]
pub(crate) struct Order(Vec<Vec<(Text, u32)>>);

impl Order {
    /// One more program, of these launches. (No core keeps anything from the program before it.)
    pub(crate) fn program(&mut self, launches: impl IntoIterator<Item = (Text, IndexSpace)>) -> Result<()> {
        let list = launches.into_iter().map(|(text, space)| Ok((text, worker_count(space)?))).collect::<Result<Vec<_>>>()?;
        if !list.is_empty() {
            self.0.push(list);
        }
        Ok(())
    }

    /// Programs seen so far, and back to that many.
    pub(crate) fn programs(&self) -> usize {
        self.0.len()
    }
    pub(crate) fn keep(&mut self, programs: usize) {
        self.0.truncate(programs);
    }
}

#[derive(Default)]
pub(crate) struct Windows {
    of: BTreeMap<Text, usize>,
    windows: Vec<KernelWindow>,
}

impl Windows {
    /// Windows of up to 64 KiB for those of `kernels` that `order` launches close to each other.
    // TODO(rusty-bends-overhaul): every kernel lies in one window at most, whole and at a place of its own.
    pub(crate) fn pack<'k>(kernels: &BTreeMap<Text, impl Borrow<Authenticated<'k>>>, order: &Order) -> Result<Self> {
        let texts: Vec<Text> = kernels.keys().copied().collect();
        let of = |&(text, workers): &(Text, u32)| -> Result<(usize, u32)> {
            Ok((texts.binary_search(&text).map_err(|_| "a launch of a kernel that is not staged")?, workers))
        };
        let lists = order.0.iter().map(|list| list.iter().map(of).collect()).collect::<Result<Vec<Vec<_>>>>()?;
        let mut packed = Self::default();
        if lists.is_empty() || texts.len() < 2 {
            return Ok(packed);
        }
        let input: Vec<&Authenticated<'k>> = kernels.values().map(Borrow::borrow).collect();
        let lists: Vec<&[(usize, u32)]> = lists.iter().map(Vec::as_slice).collect();
        for (members, window) in KernelWindow::pack(&input, &lists, WindowPacking::Mixed64)? {
            for i in members {
                window.offset_of(input[i])?;
                if packed.of.insert(texts[i], packed.windows.len()).is_some() {
                    return Err("a kernel in two instruction windows".into());
                }
            }
            packed.windows.push(window);
        }
        Ok(packed)
    }

    /// The number of the window that holds `k`, whose text is `text`, and `k` as it lies there: what to stage
    /// and to launch. None: it is by itself.
    // TODO(rusty-bends-overhaul): an entry keeps its kernel's operands, grid and local memory mode.
    pub(crate) fn entry<'a>(&'a self, text: &Text, k: &Authenticated<'a>) -> Result<Option<(usize, Authenticated<'a>)>> {
        let Some(&i) = self.of.get(text) else { return Ok(None) };
        let entry = self.windows[i].entry(k)?;
        if entry.small_vlm() != k.small_vlm() {
            return Err("an instruction window changes a kernel's local memory mode".into());
        }
        Ok(Some((i, entry)))
    }

    pub(crate) fn len(&self) -> usize {
        self.windows.len()
    }

    /// The window of each text that shares one.
    #[cfg(test)]
    pub(crate) fn shared(&self) -> &BTreeMap<Text, usize> {
        &self.of
    }
}

/// The kernels of a session, each window and each other text staged once.
pub(crate) struct Stager<'w> {
    windows: &'w Windows,
    shared: BTreeMap<usize, StagedKernel>,
    alone: BTreeMap<Text, StagedKernel>,
}

impl<'w> Stager<'w> {
    pub(crate) fn new(windows: &'w Windows) -> Self {
        Self { windows, shared: BTreeMap::new(), alone: BTreeMap::new() }
    }

    pub(crate) fn stage(&mut self, session: &mut DagSession, text: Text, k: Authenticated<'w>) -> Result<(StagedKernel, Authenticated<'w>)> {
        let (held, k) = match self.windows.entry(&text, &k)? {
            Some((i, entry)) => (self.shared.entry(i), entry),
            None => {
                let handle = match self.alone.get(&text) {
                    Some(&handle) => handle,
                    None => session.stage_kernel(&k)?,
                };
                self.alone.insert(text, handle);
                return Ok((handle, k));
            }
        };
        Ok(match held {
            Entry::Occupied(handle) => (*handle.get(), k),
            Entry::Vacant(place) => (*place.insert(session.stage_kernel(&k)?), k),
        })
    }
}

#[cfg(test)]
mod tests {
    use g2cf_exec::{kernel::Kernel, packets::PacketError};

    /// The last instructions of every text: a halt and the filling behind it.
    const HALT: [u8; 32] = [
        0x03, 0, 0x7c, 0, 0, 0, 0, 0xe0, 0x03, 0, 0, 0, 0, 0, 0, 0, //
        0x03, 0, 0x7c, 0, 0, 0, 0, 0xe0, 0x03, 0, 0, 0, 0, 0, 0, 0,
    ];

    /// What lets a kernel lie at any place of a window: no relocations (`Kernel::elf` refuses them) and a halt
    /// at its end, so it neither names an address nor runs on into the kernel behind it. (Two kernels of the graph
    /// compiler are longer than a window. `Kernel::elf` refuses them too, so no Direct engine launches them.)
    #[test]
    #[ignore = "reads the kernels in GAUDIUM_KERNELS"]
    fn every_built_kernel_can_share_a_window() {
        let dir = std::env::var("GAUDIUM_KERNELS").unwrap();
        let (mut seen, mut long) = (0, vec![]);
        for file in std::fs::read_dir(dir).unwrap().map(|f| f.unwrap().path()).filter(|f| f.extension().is_some_and(|e| e == "o")) {
            let blob = std::fs::read(&file).unwrap();
            let text = match Kernel::elf(&blob, ".text") {
                Err(PacketError::Length) => {
                    long.push(file.file_name().unwrap().to_owned());
                    continue;
                }
                k => k.unwrap_or_else(|e| panic!("{}: {e}", file.display())).text(),
            };
            assert!(text.ends_with(&HALT), "{} does not end with a halt", file.display());
            seen += 1;
        }
        long.sort();
        // (by their stems: a whole file name in this folder counts as a kernel that has a pin)
        assert_eq!(long.iter().map(|f| f.to_str().unwrap().trim_end_matches(".o")).collect::<Vec<_>>(), ["ik_w4_gu_gaudi2", "ik_w8_gu_gaudi2"]);
        assert!(seen > 500, "{seen} kernels");
    }
}

//! Kernel launches a planner names before their kernels are on the card, and what two programs must
//! have in common to be one.
use crate::engine::direct_abi::Pinned;
use crate::engine::nemochonk::cards::decode_cache::{dummy_launch, PinnedLauncher};
use crate::engine::nemochonk::experts::direct_kernels::{KernelLauncher, K};
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    tpc::{IndexSpace, Launch, Tensor},
};

/// The sizes of a tensor, at most the five a TPC tensor has.
#[derive(Clone, Copy)]
struct Dims {
    size: [u32; 5],
    len: u8,
}

impl Dims {
    fn of(s: &[u32]) -> Result<Self, String> {
        let mut size = [0; 5];
        size.get_mut(..s.len()).ok_or_else(|| format!("a TPC tensor has at most 5 dimensions, not {}", s.len()))?.copy_from_slice(s);
        Ok(Self { size, len: s.len() as u8 })
    }

    fn get(&self) -> &[u32] {
        &self.size[..usize::from(self.len)]
    }
}

enum Kernel {
    Named { k: K, views: Vec<(Span, Dims)>, space: IndexSpace },
    Pinned { p: Pinned, tensors: Vec<Tensor> },
}

/// One launch as the planner asked for it.
pub(super) struct Recorded {
    kernel: Kernel,
    scalars: Vec<u32>,
}

impl Recorded {
    #[cfg(feature = "rapid-stage")]
    pub(super) fn file(&self) -> &'static str {
        match &self.kernel {
            Kernel::Named { k, .. } => k.file(),
            Kernel::Pinned { p, .. } => p.file,
        }
    }

    pub(super) fn launch(&self, launcher: &dyn PinnedLauncher) -> Result<Launch, String> {
        match &self.kernel {
            Kernel::Named { k, views, space } => {
                let views: Vec<_> = views.iter().map(|(s, d)| (*s, d.get())).collect();
                launcher.launch(*k, &views, &self.scalars, *space)
            }
            Kernel::Pinned { p, tensors } => launcher.launch_pinned(p, tensors, &self.scalars),
        }
    }

    fn touches(&self, held: &[Span]) -> bool {
        let hit = |s: Span| held.iter().any(|h| s.overlaps(*h));
        match &self.kernel {
            Kernel::Named { views, .. } => views.iter().any(|(s, _)| hit(*s)),
            Kernel::Pinned { tensors, .. } => tensors.iter().any(|t| hit(t.buffer)),
        }
    }

    fn mix(&self, d: &mut Digest) {
        match &self.kernel {
            Kernel::Named { k, views, space } => {
                d.text(k.file());
                for (s, dims) in views {
                    d.span(*s);
                    d.words(dims.get());
                }
                d.text(&format!("{space:?}"));
            }
            Kernel::Pinned { p, tensors } => {
                d.text(p.file);
                d.text(&format!("{tensors:?}"));
            }
        }
        d.words(&self.scalars);
        #[cfg(feature = "rapid-stage")]
        if let Some(pin) = crate::engine::nemochonk::cards::direct_stage::rapid::active_kernel_pin(self.file()) {
            d.word(1);
            for chunk in pin.chunks_exact(8) {
                d.word(u64::from_le_bytes(chunk.try_into().unwrap()));
            }
        } else {
            d.word(0);
        }
    }
}

/// Records every launch and answers with one that does nothing.
pub(super) struct Recorder {
    launches: std::cell::RefCell<Vec<Recorded>>,
    dummy: Launch,
}

impl Recorder {
    pub(super) fn new() -> Result<Self, String> {
        Ok(Self { launches: Default::default(), dummy: dummy_launch()? })
    }

    pub(super) fn into_launches(self) -> Vec<Recorded> {
        self.launches.into_inner()
    }

    fn add(&self, kernel: Kernel, scalars: &[u32]) -> Launch {
        self.launches.borrow_mut().push(Recorded { kernel, scalars: scalars.to_vec() });
        self.dummy.clone()
    }
}

impl KernelLauncher for Recorder {
    fn launch(&self, k: K, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Launch, String> {
        let views = views.iter().map(|&(s, d)| Ok((s, Dims::of(d)?))).collect::<Result<_, String>>()?;
        Ok(self.add(Kernel::Named { k, views, space }, scalars))
    }
}

impl PinnedLauncher for Recorder {
    fn launch_pinned(&self, p: &Pinned, tensors: &[Tensor], scalars: &[u32]) -> Result<Launch, String> {
        Ok(self.add(Kernel::Pinned { p: *p, tensors: tensors.to_vec() }, scalars))
    }
}

pub(super) fn launches_in(nodes: &[Node]) -> usize {
    nodes.iter().filter(|n| matches!(n.op, Operation::Tpc(_))).count()
}

/// Two independent 64-bit hashes (FNV-1a and SplitMix64).
struct Digest(u64, u64);

impl Digest {
    fn word(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        let mut z = self.1.wrapping_add(v).wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        self.1 = z ^ (z >> 31);
    }

    fn words(&mut self, words: &[u32]) {
        self.word(words.len() as u64);
        words.iter().for_each(|&w| self.word(u64::from(w)));
    }

    fn text(&mut self, text: &str) {
        self.word(text.len() as u64);
        for c in text.as_bytes().chunks(8) {
            let mut word = [0; 8];
            word[..c.len()].copy_from_slice(c);
            self.word(u64::from_le_bytes(word));
        }
    }

    fn span(&mut self, s: Span) {
        self.word(s.address());
        self.word(s.bytes());
    }
}

/// A key that two programs share only if they hold the same steps on the same addresses in the same
/// order. `launches` are those of its kernels, in order. Zero, which no program shares, stands for a
/// kernel without one.
// TODO(proof #1217): it covers every step, address, size, scalar, edge and reuse span.
pub(super) fn fingerprint(nodes: &[Node], reuse: &[Span], launches: &[Recorded]) -> u128 {
    let mut d = Digest(0xcbf2_9ce4_8422_2325, 0x9e37_79b9_7f4a_7c15);
    d.word(nodes.len() as u64);
    d.word(reuse.len() as u64);
    reuse.iter().for_each(|&s| d.span(s));
    let mut launches = launches.iter();
    for n in nodes {
        d.word(n.after.len() as u64);
        n.after.iter().for_each(|&p| d.word(p as u64));
        let text = match &n.op {
            Operation::Tpc(_) => {
                let Some(launch) = launches.next() else { return 0 };
                launch.mix(&mut d);
                continue;
            }
            Operation::Gemm(g) => format!("bf16 {g:?}"),
            Operation::Fp32(g) => format!("{g:?}"),
            Operation::DenseF32(g) => format!("{g:?}"),
            Operation::Reduction(g) => format!("{g:?}"),
            Operation::Edma(copy) => format!("{copy:?}"),
            Operation::CompactMme(train) => format!("{train:?}"),
            Operation::ExternalSignal(s) => format!("{s:?}"),
            Operation::ExternalWait(w) => format!("{w:?}"),
        };
        d.text(&text);
    }
    (u128::from(d.0) << 64) | u128::from(d.1)
}

/// Whether a program may read or write a byte of `held`, the state of all users. Anything it cannot
/// look into counts as if it did.
// TODO(proof #1217): false only when no tensor, matrix, copy or reuse span overlaps `held`.
pub(super) fn touches(nodes: &[Node], reuse: &[Span], launches: &[Recorded], held: &[Span]) -> bool {
    let range = |(at, bytes): (u64, u64)| {
        bytes > 0 && held.iter().any(|h| at < h.address() + h.bytes() && h.address() < at.saturating_add(bytes))
    };
    let mut launches = launches.iter();
    reuse.iter().any(|s| held.iter().any(|h| s.overlaps(*h)))
        || nodes.iter().any(|n| match &n.op {
            Operation::Tpc(_) => launches.next().is_none_or(|l| l.touches(held)),
            Operation::Gemm(g) => g.matrix_spans().into_iter().any(range),
            Operation::Fp32(g) => g.matrix_spans().into_iter().any(range),
            Operation::DenseF32(g) => g.matrix_spans().into_iter().any(range),
            _ => true,
        })
        || launches.next().is_some()
}

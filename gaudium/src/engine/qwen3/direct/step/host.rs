//! Binds the calls of a program without a card, against the buffers a session would own: every
//! launch passes its kernel's contract, and the SDK infers the edges, refuses a program that
//! writes a byte twice, and counts the completions of one without routed experts.
use super::*;
use g2cf_exec::{packets::{SyncPool, dag::Dag}, tpc::{KERNEL_BYTES, KernelSpec}};

type Error = Box<dyn std::error::Error>;

pub(super) struct Host<'k> {
    code: Vec<Authenticated<'k>>,
    pinned: Vec<Authenticated<'k>>,
    casts: BTreeMap<u32, Authenticated<'k>>,
    lib: &'k Library,
    data: Vec<Span>,
    /// The data and one window of text for each kernel: the programs, the pinned texts, the casts.
    owned: Vec<Span>,
    text: Span,
    commands: Span,
}

impl<'k> Host<'k> {
    /// `data`: the buffers of a session, and `text` and `commands` apart from them. Only a session
    /// binds a kernel that looks up the H6 tables, so such a one's calls bind the text of another
    /// kernel under its own operands and contract: the views, and so the edges, are the same.
    pub(super) fn new(lib: &'k Library, data: &[Span], text: Span, commands: Span) -> Result<Self> {
        let texts = &lib.texts;
        let elf = |file: &str| Kernel::elf(&texts.files[file], ".text").map_err(Error::from);
        let plain = |file: &str, spec: KernelSpec<'k>| Ok::<_, Error>(!spec.authenticate(elf(file)?)?.needs_h6());
        let mut stand_in = None;
        for p in &texts.programs {
            if plain(p.file, p.spec)? {
                stand_in = Some(p.file);
                break;
            }
        }
        let stand_in = stand_in.ok_or("no kernel binds without the H6 tables")?;
        let pin = g2cf_proto::crypto::sha384(elf(stand_in)?.text());
        let own = |file: &str, spec: KernelSpec<'k>| -> Result<Authenticated<'k>> {
            let k = spec.authenticate(elf(file)?)?;
            Ok(if k.needs_h6() { KernelSpec { text_sha384: pin, ..spec }.authenticate(elf(stand_in)?)? } else { k })
        };
        let pinned = texts.pinned.iter().map(|(p, words)| match words {
            Some(w) => Ok(p.spec.authenticate_u32_slice(elf(p.file)?, *w)?),
            None => own(p.file, p.spec),
        });
        let mut owned = data.to_vec();
        owned.push(text);
        Ok(Self {
            code: texts.programs.iter().map(|p| own(p.file, p.spec)).collect::<Result<_>>()?,
            pinned: pinned.collect::<Result<_>>()?,
            casts: lib.casts.iter().map(|(&n, (p, code))| Ok((n, p.authenticate(Kernel::binary(code)?)?))).collect::<Result<_>>()?,
            lib,
            data: data.to_vec(),
            owned,
            text,
            commands,
        })
    }

    /// The nodes of `part` as a session would issue them.
    pub(super) fn check(&self, part: &Section) -> Result<Vec<Node>> {
        part.ordered(self).map_err(|e| format!("{}: {e}", part.name).into())
    }

    /// Whether every pass of experts finds its route words where the firmware reads them: word `n`
    /// of one table for descriptor `n` of the program, plain descriptors included.
    pub(super) fn routes_in_place(nodes: &[Node]) -> bool {
        let (mut before, mut table) = (0u64, None);
        nodes.iter().all(|n| match &n.op {
            Operation::CompactMme(t) => {
                let first = t.routes().address() - 4 * before;
                before += u64::from(t.slots());
                *table.get_or_insert(first) == first
            }
            Operation::Gemm(g) => { before += u64::from(g.tile_count()); true }
            Operation::Fp32(g) => { before += u64::from(g.tile_count()); true }
            Operation::Tpc(_) => true,
            _ => false,
        })
    }

    fn window(&self, i: usize) -> Result<Span> {
        Ok(self.text.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES)?)
    }

    /// The completions an owner that routes experts spends on a program without any, which it
    /// submits as a whole.
    pub(super) fn completions(&self, nodes: &[Node]) -> Result<u32> {
        let texts = self.code.iter().chain(&self.pinned).chain(self.casts.values());
        let texts = texts.enumerate().map(|(i, k)| Ok((self.window(i)?, k))).collect::<Result<Vec<_>>>()?;
        let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24)?;
        Ok(Dag::new_tiled_mixed_pipeline(nodes, &self.data, self.commands, &texts, &pool)?.increments())
    }
}

impl Infer for Host<'_> {
    fn infer(&self, nodes: Vec<Node>, reuse: &[Span]) -> Result<Vec<Node>> {
        Ok(Dag::with_tiled_reuse(nodes, &self.owned, reuse)?)
    }
}

impl Bind for Host<'_> {
    fn work(&self, call: &Call) -> Result<Operation> {
        let bind = |k: &Authenticated<'_>, at: usize, file: &str, io: &[Tensor], scalars: &[u32], space| {
            let l = k.launch(&self.owned, self.window(at)?, io, scalars, space, Cache::Prefetch);
            Ok(Operation::Tpc(l.map_err(|e| format!("bind {file}: {e}"))?))
        };
        match call {
            Call::Project(op) => Ok(op.clone()),
            Call::Cast(n, g, io) => bind(&self.casts[n], self.code.len() + self.pinned.len() + self.casts.range(..n).count(), "cast", io, &[], *g),
            Call::Kernel(i, io) => {
                let p = &self.lib.texts.programs[*i];
                bind(&self.code[*i], *i, p.file, io, p.sig.scalars, p.sig.space)
            }
            Call::Expert(i, io, scalars) => {
                let p = &self.lib.texts.pinned[*i].0;
                bind(&self.pinned[*i], self.code.len() + *i, p.file, io, scalars, p.space)
            }
            Call::Routed(train, _) => Ok(Operation::CompactMme(train.clone())),
            Call::Waiting(_) => Err("an expert pass that was not placed".into()),
        }
    }
}

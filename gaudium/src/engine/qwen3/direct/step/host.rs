//! Binds the calls of a program without a card, against the buffers a session would own: every
//! launch passes its kernel's contract, and the SDK infers the edges, refuses a program that
//! writes a byte twice or reads one that nothing wrote, and counts the command pages of one without
//! routed experts. Programs lowered without kernel objects (`Library::unread`) bind a stand-in text
//! under their own operands and contracts, which leaves the SDK the same views to check.
use super::*;
use g2cf_exec::{packets::{SyncPool, dag::{CompactOwner, Dag}}, tpc::{KERNEL_BYTES, KernelSpec}};
use g2cf_proto::mme_indirect::{CAP_ALL, CAP_COMPACT_PITCHES, CAP_COMPACT_SRAM_B};

type Error = Box<dyn std::error::Error>;

/// The calls of `parts` over a session's buffers `data`, and the command pages the SDK takes for them.
pub(in super::super) fn exact(lib: &Library, parts: &[Section], data: &[Span]) -> Result<[usize; 2]> {
    use g2cf_exec::arena::Arena;
    let text = Arena::hbm(0x1001_60f8_0000_0000, 1024 * KERNEL_BYTES)?.backing();
    let commands = Arena::hbm(0x1001_60fc_5000_0000, 64 << 20)?.backing();
    let host = Host::new(lib, data, text, commands)?;
    let mut out = [0; 2];
    for p in parts {
        let list = host.check(p)?;
        out[0] += list.len();
        out[1] += Dag::tiled_window_pages(&list, &p.reuse, 128)?;
    }
    Ok(out)
}

/// The text of a kernel that was not read.
static NO_TEXT: [u8; 32] = [0; 32];

pub(in super::super) struct Host<'k> {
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
    pub(in super::super) fn new(lib: &'k Library, data: &[Span], text: Span, commands: Span) -> Result<Self> {
        let texts = &lib.texts;
        let elf = |file: &str| Kernel::elf(&texts.files[file], ".text").map_err(Error::from);
        let plain = |file: &str, spec: KernelSpec<'k>| Ok::<_, Error>(!spec.authenticate(elf(file)?)?.needs_h6());
        let mut other = None;
        for p in &texts.programs {
            if !texts.unread && plain(p.file, p.spec)? {
                other = Some(p.file);
                break;
            }
        }
        if !texts.unread && other.is_none() {
            return Err("no kernel binds without the H6 tables".into());
        }
        let stand_in = || other.map_or_else(|| Kernel::binary(&NO_TEXT).map_err(Error::from), &elf);
        let pin = g2cf_proto::crypto::sha384(stand_in()?.text());
        let own = |file: &str, spec: KernelSpec<'k>| -> Result<Authenticated<'k>> {
            if !texts.unread {
                let k = spec.authenticate(elf(file)?)?;
                if !k.needs_h6() {
                    return Ok(k);
                }
            }
            Ok(KernelSpec { text_sha384: pin, ..spec }.authenticate(stand_in()?)?)
        };
        let pinned = texts.pinned.iter().map(|(p, words)| match words {
            Some(w) if texts.unread => Ok(KernelSpec { text_sha384: pin, ..p.spec }.authenticate_u32_slice(stand_in()?, *w)?),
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
    pub(in super::super) fn check(&self, part: &Section) -> Result<Vec<Node>> {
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

    fn staged(&self) -> Result<Vec<(Span, &Authenticated<'k>)>> {
        let texts = self.code.iter().chain(&self.pinned).chain(self.casts.values());
        texts.enumerate().map(|(i, k)| Ok((self.window(i)?, k))).collect()
    }

    /// The command pages of a program with routed experts, as an owner of `table` for its run tables
    /// encodes it.
    pub(in super::super) fn encoded(&self, nodes: &[Node], table: Span) -> Result<usize> {
        let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 128, 640, 512)?;
        let owner = CompactOwner { table, depth: 128, caps: CAP_ALL | CAP_COMPACT_SRAM_B | CAP_COMPACT_PITCHES };
        Ok(Dag::new_tiled_mixed_routed(nodes, &self.data, self.commands, &self.staged()?, &pool, owner)?.command_pages())
    }

    /// The completions an owner that routes experts spends on a program without any, which it
    /// submits as a whole.
    pub(super) fn completions(&self, nodes: &[Node]) -> Result<u32> {
        let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24)?;
        Ok(Dag::new_tiled_mixed_pipeline(nodes, &self.data, self.commands, &self.staged()?, &pool)?.increments())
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

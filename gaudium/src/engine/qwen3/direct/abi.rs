//! Each authorized text is tied to a concrete set of dimensions, operands,
//! index-space partitions and scalar words before any kernel is staged.
use super::{Error, Result};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    kernel::Kernel,
    packets::PacketError,
    runtime::dag::{DagBinder, DagSession, StagedKernel},
    tpc::{Authenticated, Cache, Element, IndexSpace, KernelSpec, Launch, Operand, Tensor},
};
use std::{collections::BTreeMap, path::Path};
use Operand::{Input, Output};

pub(super) const fn pin(hex: &str) -> [u8; 48] {
    let h = hex.as_bytes();
    assert!(h.len() == 96);
    let mut v = [0; 48];
    let mut i = 0;
    while i < h.len() {
        let n = match h[i] {
            c @ b'0'..=b'9' => c - b'0',
            c @ b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("invalid pin"),
        };
        v[i / 2] = (v[i / 2] << 4) | n;
        i += 1;
    }
    v
}
#[derive(Clone, Copy, Debug)]
pub(super) struct Sig {
    pub(super) ops: &'static [Operand],
    pub(super) dims: &'static [&'static [u32]],
    pub(super) space: IndexSpace,
    pub(super) scalars: &'static [u32],
}
fn etype(op: Operand) -> Element {
    match op {
        Input(k) | Output(k) => k,
    }
}
impl Sig {
    // TODO(rusty-bends-overhaul): every touched byte belongs to an exact
    // dense operand and no write aliases another live input or output.
    pub(super) fn validate(
        &self,
        args: &[Tensor],
        scalars: &[u32],
        space: &IndexSpace,
    ) -> std::result::Result<(), PacketError> {
        if args.len() != self.ops.len()
            || args.len() != self.dims.len()
            || scalars != self.scalars
            || *space != self.space
            || args.is_empty()
            || args.len() > 16
        {
            return Err(PacketError::Job);
        }
        for (i, v) in args.iter().enumerate() {
            let span = v.buffer;
            let el = etype(self.ops[i]);
            let check = self.dims[i]
                .iter()
                .try_fold(el.bytes(), |p, &s| p.checked_mul(u64::from(s)));
            if !span.address().is_multiple_of(CACHE_LINE)
                || check != Some(span.bytes())
                || *v != Tensor::dense(span, self.dims[i])?
            {
                return Err(PacketError::Job);
            }
            if args[..i].iter().enumerate().any(|(j, t)| {
                (matches!(self.ops[i], Output(_)) || matches!(self.ops[j], Output(_)))
                    && span.overlaps(t.buffer)
            }) {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    }
}
#[derive(Clone, Copy)]
pub(super) struct Program {
    pub(super) file: &'static str,
    pub(super) spec: KernelSpec<'static>,
    pub(super) sig: &'static Sig,
}
impl Program {
    pub(super) fn args(self, views: &[Span]) -> Result<Vec<Tensor>> {
        let args = views
            .iter()
            .zip(self.sig.dims)
            .map(|(&part, dims)| Tensor::dense(part, dims))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if args.len() != views.len()
            || !matches!(
                (self.spec.validate)(&args, self.sig.scalars, &self.sig.space),
                Ok(())
            )
        {
            return Err(format!(
                "invalid tensor view for {}: {:?}, expected {:?}",
                self.file,
                views.iter().map(|v| v.bytes()).collect::<Vec<_>>(),
                self.sig.dims
            )
            .into());
        }
        Ok(args)
    }
    pub(super) fn authenticate(self, blob: &[u8]) -> Result<Authenticated<'_>> {
        self.spec
            .authenticate(Kernel::elf(blob, ".text")?)
            .map_err(|e| format!("authenticate {}: {e}", self.file).into())
    }
}
pub(super) const fn space(grid: [u32; 5], bx: [u32; 5]) -> IndexSpace {
    let mut count = 1;
    let mut i = 0;
    while i < 5 {
        assert!(bx[i] > 0 && bx[i] <= grid[i]);
        count *= grid[i].div_ceil(bx[i]);
        i += 1;
    }
    assert!(count > 0 && count <= 24);
    IndexSpace {
        base: [0; 5],
        grid,
        box_size: bx,
        first_tpc: 0,
    }
}
macro_rules! signature {
    ($file:expr,$hash:expr,$space:expr,$scalars:expr,$($op:expr=>$dims:expr),+ $(,)?)=>{{
        use super::abi::{Sig,Program};
        const SIG:Sig=Sig{ops:&[$($op),+],dims:&[$(&$dims),+],scalars:&$scalars,space:$space};
        Program{file:$file,
            spec:g2cf_exec::tpc::KernelSpec{text_sha384:$hash,operands:SIG.ops,scalar_words:SIG.scalars.len(),validate:|x,p,g|SIG.validate(x,p,g)},sig:&SIG}
    }}
}
pub(super) use signature;

pub(super) type Slot = usize;
pub(super) struct Texts {
    programs: Vec<Program>,
    files: BTreeMap<&'static str, Vec<u8>>,
    slots: BTreeMap<(&'static str, usize), Slot>,
}
pub(super) struct Bound<'k> {
    code: Vec<Authenticated<'k>>,
    handles: Vec<StagedKernel>,
    programs: &'k [Program],
}
impl Texts {
    pub(super) fn new() -> Self {
        Self {
            programs: vec![],
            files: BTreeMap::new(),
            slots: BTreeMap::new(),
        }
    }
    pub(super) fn load(&mut self, p: Program, path: &Path) -> Result<Slot> {
        let key = (p.file, p.sig as *const _ as usize);
        if let Some(&slot) = self.slots.get(&key) {
            let q = self.programs[slot];
            if q.file != p.file || q.spec.text_sha384 != p.spec.text_sha384 {
                return Err("conflicting static signatures".into());
            }
            return Ok(slot);
        }
        let file = match self.files.entry(p.file) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let b = std::fs::read(path.join(p.file))
                    .map_err(|e| format!("load {}: {e}", p.file))?;
                if b.is_empty() || b.len() > 2 << 20 {
                    return Err("invalid kernel size".into());
                }
                e.insert(b)
            }
        };
        p.authenticate(file)?;
        let slot = self.programs.len();
        self.programs.push(p);
        self.slots.insert(key, slot);
        Ok(slot)
    }
    pub(super) fn stage(&self, s: &mut DagSession) -> Result<Bound<'_>> {
        let mut code = vec![];
        let mut handles = vec![];
        let mut images = BTreeMap::new();
        for &p in &self.programs {
            let k = p.authenticate(&self.files[p.file])?;
            let h = match images.get(p.file) {
                Some(&h) => h,
                None => {
                    let h = s.stage_kernel(&k)?;
                    images.insert(p.file, h);
                    h
                }
            };
            code.push(k);
            handles.push(h);
        }
        Ok(Bound {
            code,
            handles,
            programs: &self.programs,
        })
    }
}
impl Bound<'_> {
    pub(super) fn launch(&self, b: &DagBinder<'_>, i: Slot, args: &[Tensor]) -> Result<Launch> {
        let p = self
            .programs
            .get(i)
            .ok_or_else(|| Error::from("missing program"))?;
        b.tpc_launch(
            self.handles[i],
            &self.code[i],
            args,
            p.sig.scalars,
            p.sig.space,
            Cache::Prefetch,
        )
        .map_err(|e| format!("bind {}: {e}", p.file).into())
    }
}

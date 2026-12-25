//! Shared Direct-SCAL TPC ABI validation, tensor building, and kernel staging.
//!
//! Each authorized text is tied to a concrete set of dimensions, operands,
//! index-space partitions and scalar words before any kernel is staged.
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    kernel::Kernel,
    packets::{dag::Operation, PacketError},
    runtime::dag::{DagBinder, DagSession, StagedKernel},
    tpc::{
        Authenticated, Cache, Element, IndexSpace, KernelSpec, KernelWindow, Launch, Operand,
        Tensor, U32Slice, WindowPacking,
    },
};
use std::{collections::BTreeMap, path::Path};
use Operand::{Input, Output};

type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

pub(crate) const fn pin(hex: &str) -> [u8; 48] {
    let h = hex.as_bytes();
    assert!(h.len() == 96);
    let mut v = [0; 48];
    let mut i = 0;
    while i < h.len() {
        let n = match h[i] {
            c @ b'0'..=b'9' => c - b'0',
            c @ b'a'..=b'f' => c - b'a' + 10,
            _ => panic!("invalid sha384 pin"),
        };
        v[i / 2] = (v[i / 2] << 4) | n;
        i += 1;
    }
    v
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Sig {
    pub(crate) ops: &'static [Operand],
    pub(crate) dims: &'static [&'static [u32]],
    pub(crate) space: IndexSpace,
    pub(crate) scalars: &'static [u32],
}

fn etype(op: Operand) -> Element {
    match op {
        Input(k) | Output(k) => k,
    }
}

/// A signature dimension that the view sets, from 1 up to `max`: the extent of a cache that
/// follows the served context. One such dimension per operand at most.
pub(crate) const fn extent(max: u32) -> u32 {
    EXTENT | max
}
const EXTENT: u32 = 1 << 31;

/// Whether signature dimensions `dims` are all fixed (none is an [`extent`]).
pub(crate) fn fixed(dims: &[u32]) -> bool {
    dims.iter().all(|&d| d & EXTENT == 0)
}

/// `dims` with its extent dimension (see [`extent`]) set from a view of `bytes` bytes of `el`.
// TODO(rusty-bends-overhaul): a resolved operand is dense, holds exactly the view's bytes, and its
// extent is positive and no larger than the signature allows.
pub(crate) fn resolve(dims: &[u32], el: Element, bytes: u64) -> Option<Vec<u32>> {
    let fixed = dims
        .iter()
        .filter(|&&d| d & EXTENT == 0)
        .try_fold(el.bytes(), |p, &s| p.checked_mul(u64::from(s)))?;
    let mut out = dims.to_vec();
    match dims.iter().position(|&d| d & EXTENT != 0) {
        None => Some(out),
        Some(i) if dims[i + 1..].iter().all(|&d| d & EXTENT == 0) => {
            let n = bytes / fixed;
            (fixed != 0 && bytes % fixed == 0 && n >= 1 && n <= u64::from(dims[i] & !EXTENT)).then(|| {
                out[i] = n as u32;
                out
            })
        }
        Some(_) => None,
    }
}

/// The signature dimension of the two blocks that a matrix product with diagonal halves stores. An
/// operand that reads the outputs of such products, one after the other, has the dimensions
/// `[columns of a block, rows of a head, heads of a block, HALVES, products]` and the view's bytes
/// are all of those outputs, but its elements are those of the blocks alone.
pub(crate) const HALVES: u32 = 1 << 30 | 2;

/// The tensor of an operand of signature dimensions `dims` in `span`: dense, or the blocks of
/// products with diagonal halves (see [`HALVES`]).
// TODO(rusty-bends-overhaul): a tensor addresses no element outside its span, and the blocks of
// halves are exactly the elements that `Fp32Gemm::with_diagonal_halves` stores.
pub(crate) fn tensor(dims: &[u32], el: Element, span: Span) -> Option<Tensor> {
    let &[half, rows, heads, HALVES, products] = dims else {
        let dims = resolve(dims, el, span.bytes())?;
        let bytes = dims.iter().try_fold(el.bytes(), |p, &s| p.checked_mul(u64::from(s)))?;
        return (bytes == span.bytes()).then(|| Tensor::dense(span, &dims).ok())?;
    };
    let row = half.checked_mul(2)?;
    let head = rows.checked_mul(row)?;
    let block = heads.checked_mul(head)?;
    let size = [half, rows, heads, 2, products];
    let mut stride = [1, row, head, block.checked_add(half)?, block.checked_mul(2)?];
    for (step, _) in stride.iter_mut().zip(size).skip(1).filter(|(_, n)| *n == 1) {
        *step = 0;
    }
    let bytes = (2 * u64::from(block)).checked_mul(u64::from(products))?.checked_mul(el.bytes())?;
    (bytes == span.bytes() && !size.contains(&0)).then_some(Tensor { buffer: span, size, stride })
}

/// Whether concrete `dims` are those of signature dimensions `sig` (an extent dimension takes
/// any value from 1 up to its bound).
pub(crate) fn dims_match(sig: &[u32], dims: &[u32]) -> bool {
    sig.len() == dims.len()
        && sig.iter().zip(dims).all(|(&s, &d)| {
            if s & EXTENT == 0 {
                s == d
            } else {
                (1..=s & !EXTENT).contains(&d)
            }
        })
}

impl Sig {
    // TODO(rusty-bends-overhaul): every touched byte belongs to an exact
    // operand and no write aliases another live input or output.
    pub(crate) fn validate(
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
            if !span.address().is_multiple_of(CACHE_LINE) || tensor(self.dims[i], etype(self.ops[i]), span) != Some(*v) {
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
pub(crate) struct Program {
    pub(crate) file: &'static str,
    pub(crate) spec: KernelSpec<'static>,
    pub(crate) sig: &'static Sig,
}

impl Program {
    pub(crate) fn args(self, views: &[Span]) -> Result<Vec<Tensor>> {
        self.args_with_scalars(views, self.sig.scalars)
    }

    /// What a launch on `io` runs, but for the addresses.
    #[cfg(test)]
    pub(crate) fn told(self, io: &[Tensor]) -> String {
        format!("{} {:?} {:?} {:?}", self.file, self.sig.scalars, self.sig.space, io.iter().map(|t| t.size).collect::<Vec<_>>())
    }

    pub(crate) fn args_with_scalars(self, views: &[Span], scalars: &[u32]) -> Result<Vec<Tensor>> {
        let args = views
            .iter()
            .zip(self.sig.dims.iter().zip(self.sig.ops))
            .map(|(&part, (dims, &op))| {
                Ok(tensor(dims, etype(op), part).ok_or("a view outside its extent")?)
            })
            .collect::<Result<Vec<_>>>()?;
        if args.len() != views.len()
            || !matches!(
                (self.spec.validate)(&args, scalars, &self.sig.space),
                Ok(())
            )
        {
            return Err(format!(
                "invalid tensor view or scalars for {}: {:?}, expected {:?}",
                self.file,
                views.iter().map(|v| v.bytes()).collect::<Vec<_>>(),
                self.sig.dims
            )
            .into());
        }
        Ok(args)
    }

    /// Build dense tensors with caller-provided dimensions (for contracts whose trailing
    /// dimension varies with runtime configuration such as `kv_chunks`), validating against
    /// `self.spec.validate` before returning.
    pub(crate) fn args_with_dims(
        self,
        views: &[(Span, &[u32])],
        scalars: &[u32],
    ) -> Result<Vec<Tensor>> {
        let args = views
            .iter()
            .map(|&(part, dims)| Tensor::dense(part, dims))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if args.len() != self.sig.ops.len()
            || !matches!(
                (self.spec.validate)(&args, scalars, &self.sig.space),
                Ok(())
            )
        {
            return Err(format!(
                "invalid dynamic tensor views or scalars for {}: {:?}",
                self.file,
                views.iter().map(|(v, d)| (v.bytes(), *d)).collect::<Vec<_>>(),
            )
            .into());
        }
        Ok(args)
    }

    pub(crate) fn authenticate(self, blob: &[u8]) -> Result<Authenticated<'_>> {
        self.spec
            .authenticate(Kernel::elf(blob, ".text")?)
            .map_err(|e| format!("authenticate {}: {e}", self.file).into())
    }
}

/// Bind host-only launches against the real operands, scalar count, word slices and validator.
/// Only a session installs the H6 tables. Where those are needed or no objects were supplied,
/// use one empty instruction bundle. This cannot check instructions or code size.
#[cfg(test)]
pub(crate) fn host_kernel<'a>(
    spec: KernelSpec<'a>,
    words: Option<U32Slice>,
    real: Option<Authenticated<'a>>,
) -> Result<Authenticated<'a>> {
    if let Some(k) = real.filter(|k| !k.needs_h6()) {
        return Ok(k);
    }
    static NO_TEXT: [u8; 32] = [0; 32];
    let spec = KernelSpec { text_sha384: g2cf_proto::crypto::sha384(&NO_TEXT), ..spec };
    let kernel = Kernel::binary(&NO_TEXT)?;
    Ok(match words {
        Some(words) => spec.authenticate_u32_slice(kernel, words)?,
        None => spec.authenticate(kernel)?,
    })
}

/// The index space of one point.
pub(crate) const ONE: IndexSpace = IndexSpace {
    base: [0; 5],
    grid: [1; 5],
    box_size: [1; 5],
    first_tpc: 0,
};

// TODO(rusty-bends-overhaul): Whole boxes cover every point once in a single SDK round.
pub(crate) const fn grid([x, y]: [u32; 2], width: u32) -> IndexSpace {
    assert!(x > 0 && y > 0 && width > 0 && x.is_multiple_of(width) && x / width <= 24 / y);
    IndexSpace {
        grid: [x, y, 1, 1, 1],
        box_size: [width, 1, 1, 1, 1],
        ..ONE
    }
}

// TODO(rusty-bends-overhaul): Whole boxes cover every point once in a single SDK round.
pub(crate) const fn boxes([x, y]: [u32; 2], [w, h]: [u32; 2]) -> IndexSpace {
    assert!(w > 0 && h > 0 && x.is_multiple_of(w) && y.is_multiple_of(h));
    assert!((x / w) * (y / h) <= 24);
    IndexSpace {
        grid: [x, y, 1, 1, 1],
        box_size: [w, h, 1, 1, 1],
        ..ONE
    }
}

/// The cores a kernel launch can use at once.
pub(crate) const CORES: u32 = 24;

/// Boxes whose last one per axis may be smaller, so a count that 24 does not divide still uses
/// (nearly) every core.
// TODO(rusty-bends-overhaul): the boxes cover every point once, at most one box per core. Only
// for kernels whose points depend on no other point of their box. Where boxes write into a cache line in
// common, as those that give a few bytes a slot do, each writes only its own bytes of it.
pub(crate) const fn split([x, y]: [u32; 2], [w, h]: [u32; 2]) -> IndexSpace {
    assert!(w > 0 && h > 0 && w <= x && h <= y);
    assert!(x.div_ceil(w) * y.div_ceil(h) <= CORES);
    IndexSpace {
        grid: [x, y, 1, 1, 1],
        box_size: [w, h, 1, 1, 1],
        ..ONE
    }
}

/// The boxes a row kernel is cut into: the prompt-only widths use every core, other steps 16.
pub(crate) const fn row_boxes(rows: u32) -> u32 {
    if rows > 64 {
        CORES
    } else {
        16
    }
}

/// Rows in one box of a kernel that works row by row.
pub(crate) const fn row_box(rows: u32) -> u32 {
    rows.div_ceil(row_boxes(rows))
}

/// Checks a dense operand: whole cache lines from its start, and exactly the bytes of `dims`.
pub(crate) fn dense(tensor: &Tensor, dims: &[u32], bytes: u64) -> std::result::Result<(), PacketError> {
    if !tensor.buffer.address().is_multiple_of(CACHE_LINE)
        || *tensor != Tensor::dense(tensor.buffer, dims)?
        || tensor.buffer.bytes() != bytes * dims.iter().copied().map(u64::from).product::<u64>()
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// A pinned kernel with one launch of it: its scalars and its index space.
#[derive(Clone, Copy)]
pub(crate) struct Pinned {
    pub file: &'static str,
    pub spec: KernelSpec<'static>,
    pub scalars: &'static [u32],
    pub space: IndexSpace,
}

/// An object, the build that some launches take in its place, and the digest of that build's text.
pub(crate) type Build = (&'static str, &'static str, [u8; 48]);

impl Pinned {
    pub(crate) fn authenticate(self, blob: &[u8], words: Option<U32Slice>) -> Result<Authenticated<'_>> {
        let kernel = Kernel::elf(blob, ".text")?;
        match words {
            Some(words) => self.spec.authenticate_u32_slice(kernel, words),
            None => self.spec.authenticate(kernel),
        }
        .map_err(|e| format!("authenticate {}: {e}", self.file).into())
    }

    /// The program with its object replaced by the build `builds` has for it, if any.
    // TODO(rusty-bends-overhaul): a build replaces the file and its digest together, never the
    // operands, scalars, index space or validation.
    pub(crate) fn rebuilt(mut self, builds: &[Build]) -> Self {
        if let Some(&(_, file, text)) = builds.iter().find(|b| b.0 == self.file) {
            self.file = file;
            self.spec.text_sha384 = text;
        }
        self
    }
}

pub(crate) const fn space(grid: [u32; 5], bx: [u32; 5]) -> IndexSpace {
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
        const SIG: $crate::engine::direct_abi::Sig = $crate::engine::direct_abi::Sig {
            ops: &[$($op),+],
            dims: &[$(&$dims),+],
            scalars: &$scalars,
            space: $space,
        };
        $crate::engine::direct_abi::Program {
            file: $file,
            spec: g2cf_exec::tpc::KernelSpec {
                text_sha384: $hash,
                operands: SIG.ops,
                scalar_words: SIG.scalars.len(),
                validate: |x, p, g| SIG.validate(x, p, g),
            },
            sig: &SIG,
        }
    }}
}
pub(crate) use signature;

pub(crate) type Slot = usize;

/// Active TPC workers covered by `space` (must start at rank 0 and cover `1..=24` cores).
pub(crate) fn worker_count(space: IndexSpace) -> Result<u32> {
    if space.first_tpc != 0 {
        return Err("TPC window packing requires first_tpc == 0".into());
    }
    let workers = space
        .grid
        .into_iter()
        .zip(space.box_size)
        .try_fold(1u32, |acc, (n, b)| {
            (b > 0 && n >= b).then(|| acc.checked_mul(n.div_ceil(b))).flatten()
        })
        .ok_or("invalid TPC index space")?;
    if !(1..=24).contains(&workers) {
        return Err("TPC worker count outside 1..=24".into());
    }
    Ok(workers)
}

/// Shared packed TPC instruction windows built by [`KernelWindow::pack`].
/// Owns the combined window texts so [`Bound`] can borrow authenticated entries
/// with the same lifetime as [`Texts`].
#[derive(Default)]
pub(crate) struct PackedWindows {
    by_digest: BTreeMap<[u8; 48], usize>,
    windows: Vec<KernelWindow>,
}

impl PackedWindows {
    pub(crate) fn window_count(&self) -> usize {
        self.windows.len()
    }
}

pub(crate) struct Texts {
    pub(crate) programs: Vec<Program>,
    pub(crate) files: BTreeMap<&'static str, Vec<u8>>,
    slots: BTreeMap<(&'static str, usize), Slot>,
    /// Launches whose scalars change from call to call, by [`Texts::load_pinned`].
    pub(crate) pinned: Vec<(Pinned, Option<U32Slice>)>,
    packed: PackedWindows,
    /// Take the programs without reading their objects: a lowering to compare or to count, never
    /// to stage.
    pub(crate) unread: bool,
}

pub(crate) struct Bound<'k> {
    code: Vec<Authenticated<'k>>,
    handles: Vec<StagedKernel>,
    pub(crate) programs: &'k [Program],
    pinned: Vec<(Authenticated<'k>, StagedKernel, IndexSpace)>,
}

impl Texts {
    pub(crate) fn new() -> Self {
        Self {
            programs: vec![],
            files: BTreeMap::new(),
            slots: BTreeMap::new(),
            pinned: vec![],
            packed: PackedWindows::default(),
            unread: false,
        }
    }

    pub(crate) fn load(&mut self, p: Program, path: &Path) -> Result<Slot> {
        let key = (p.file, p.sig as *const _ as usize);
        if let Some(&slot) = self.slots.get(&key) {
            let q = self.programs[slot];
            if q.file != p.file || q.spec.text_sha384 != p.spec.text_sha384 {
                return Err("conflicting static signatures".into());
            }
            return Ok(slot);
        }
        if self.unread {
            self.programs.push(p);
            self.slots.insert(key, self.programs.len() - 1);
            return Ok(self.programs.len() - 1);
        }
        p.authenticate(self.object(p.file, path)?)?;
        let slot = self.programs.len();
        self.programs.push(p);
        self.slots.insert(key, slot);
        Ok(slot)
    }

    fn object(&mut self, file: &'static str, path: &Path) -> Result<&[u8]> {
        Ok(match self.files.entry(file) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => {
                let b = std::fs::read(path.join(file))
                    .map_err(|e| format!("load {}: {e}", path.join(file).display()))?;
                if b.is_empty() || b.len() > 2 << 20 {
                    return Err("invalid kernel size".into());
                }
                e.insert(b)
            }
        })
    }

    #[cfg(test)]
    pub(crate) fn pinned_file(&self, i: Slot) -> &'static str {
        self.pinned[i].0.file
    }

    /// The slot [`Texts::load_pinned`] gave this launch.
    pub(crate) fn slot(&self, p: Pinned, words: Option<U32Slice>) -> Option<Slot> {
        self.pinned.iter().position(|(q, w)| {
            (q.file, q.spec.text_sha384, q.spec.operands, q.spec.scalar_words, q.space, *w)
                == (p.file, p.spec.text_sha384, p.spec.operands, p.spec.scalar_words, p.space, words)
                && std::ptr::fn_addr_eq(q.spec.validate, p.spec.validate)
        })
    }

    /// The slot of a pinned launch, whose calls bring their own scalars. `words`: the slot words it
    /// writes, for a program that publishes routes.
    // TODO(rusty-bends-overhaul): two launches share a slot only with one text, one check, one
    // index space and one published extent.
    pub(crate) fn load_pinned(&mut self, p: Pinned, words: Option<U32Slice>, path: &Path) -> Result<Slot> {
        if let Some(slot) = self.slot(p, words) {
            return Ok(slot);
        }
        if !self.unread {
            p.authenticate(self.object(p.file, path)?, words)?;
        }
        self.pinned.push((p, words));
        Ok(self.pinned.len() - 1)
    }

    /// Pack distinct authenticated kernel texts into shared 32/64 KiB TPC
    /// instruction windows (`WindowPacking::Mixed32`) following the visit
    /// sequences in `visits`. Call [`Self::stage_packed`] afterwards to stage
    /// each shared window and each remaining standalone text once.
    // TODO(rusty-bends-overhaul): every packed entry preserves its authenticated
    // text digest, small_vlm mode and H6 lookup requirement.
    pub(crate) fn pack_windows(&mut self, visits: &[&[(Slot, u32)]]) -> Result<usize> {
        let mut unique_digests: Vec<[u8; 48]> = Vec::new();
        let mut digest_to_idx: BTreeMap<[u8; 48], usize> = BTreeMap::new();
        let mut unique_prog: Vec<Program> = Vec::new();
        for &p in &self.programs {
            if let std::collections::btree_map::Entry::Vacant(e) =
                digest_to_idx.entry(p.spec.text_sha384)
            {
                let idx = unique_digests.len();
                e.insert(idx);
                unique_digests.push(p.spec.text_sha384);
                unique_prog.push(p);
            }
        }
        let mut packed = PackedWindows::default();
        if unique_prog.len() >= 2 {
            let unique_auth: Vec<Authenticated<'_>> = unique_prog
                .iter()
                .map(|p| p.authenticate(&self.files[p.file]))
                .collect::<Result<Vec<_>>>()?;
            let refs: Vec<&Authenticated<'_>> = unique_auth.iter().collect();
            let mut mapped: Vec<Vec<(usize, u32)>> = Vec::new();
            for &seq in visits {
                let mut cur = Vec::with_capacity(seq.len());
                for &(slot, workers) in seq {
                    let p = self.programs.get(slot).ok_or("packed visit slot out of range")?;
                    if !(1..=24).contains(&workers) {
                        return Err("packed visit worker count outside 1..=24".into());
                    }
                    cur.push((digest_to_idx[&p.spec.text_sha384], workers));
                }
                if !cur.is_empty() {
                    mapped.push(cur);
                }
            }
            if mapped.is_empty() {
                let mut fallback = Vec::with_capacity(self.programs.len());
                for p in &self.programs {
                    fallback.push((digest_to_idx[&p.spec.text_sha384], worker_count(p.sig.space)?));
                }
                if !fallback.is_empty() {
                    mapped.push(fallback);
                }
            }
            if !mapped.is_empty() {
                let list_refs: Vec<&[(usize, u32)]> = mapped.iter().map(Vec::as_slice).collect();
                let groups = KernelWindow::pack(&refs, &list_refs, WindowPacking::Mixed32)?;
                for (members, w) in groups {
                    let w_idx = packed.windows.len();
                    for &m in &members {
                        let _ = w.offset_of(refs[m])?;
                        if packed.by_digest.insert(unique_digests[m], w_idx).is_some() {
                            return Err("duplicate kernel in packed window".into());
                        }
                    }
                    packed.windows.push(w);
                }
            }
        }
        self.packed = packed;
        Ok(self.packed.window_count())
    }

    /// Stage all kernels previously packed by [`Self::pack_windows`] into
    /// `session`, sharing one staged handle per packed window and deduplicating
    /// repeated ELF binaries across slots.
    pub(crate) fn stage_packed(&self, session: &mut DagSession) -> Result<Bound<'_>> {
        if !self.pinned.is_empty() {
            return Err("pinned launches are staged by text".into());
        }
        let mut window_handles: BTreeMap<usize, StagedKernel> = BTreeMap::new();
        let mut single_handles: BTreeMap<[u8; 48], StagedKernel> = BTreeMap::new();
        let mut code = Vec::with_capacity(self.programs.len());
        let mut handles = Vec::with_capacity(self.programs.len());
        for &p in &self.programs {
            let k = p.authenticate(&self.files[p.file])?;
            if let Some(&w_idx) = self.packed.by_digest.get(&p.spec.text_sha384) {
                let entry = self.packed.windows[w_idx].entry(&k)?;
                if entry.small_vlm() != k.small_vlm() {
                    return Err("packed TPC window changed VLM mode".into());
                }
                let h = match window_handles.get(&w_idx) {
                    Some(&h) => h,
                    None => {
                        let h = session.stage_kernel(&entry)?;
                        window_handles.insert(w_idx, h);
                        h
                    }
                };
                code.push(entry);
                handles.push(h);
            } else {
                let h = match single_handles.get(&p.spec.text_sha384) {
                    Some(&h) => h,
                    None => {
                        let h = session.stage_kernel(&k)?;
                        single_handles.insert(p.spec.text_sha384, h);
                        h
                    }
                };
                code.push(k);
                handles.push(h);
            }
        }
        Ok(Bound {
            code,
            handles,
            programs: &self.programs,
            pinned: vec![],
        })
    }

    /// Number of packed multi-kernel instruction windows staged on the last [`Self::stage_packed`].
    pub(crate) fn packed_window_count(&self) -> usize {
        self.packed.window_count()
    }

    pub(crate) fn stage<'a>(
        &'a self,
        mut register: impl FnMut(
            [u8; 48],
            Authenticated<'a>,
        ) -> Result<(StagedKernel, Authenticated<'a>)>,
    ) -> Result<Bound<'a>> {
        let mut code = vec![];
        let mut handles = vec![];
        for &p in &self.programs {
            let k = p.authenticate(&self.files[p.file])?;
            let (h, k) = register(p.spec.text_sha384, k)?;
            code.push(k);
            handles.push(h);
        }
        let pinned = self.pinned.iter().map(|&(p, words)| {
            let (h, k) = register(p.spec.text_sha384, p.authenticate(&self.files[p.file], words)?)?;
            Ok((k, h, p.space))
        });
        let pinned = pinned.collect::<Result<_>>()?;
        Ok(Bound {
            code,
            handles,
            programs: &self.programs,
            pinned,
        })
    }
}

impl Bound<'_> {
    /// Binds a kernel, by its slot, to views and scalars that its contract accepts.
    pub(crate) fn binder<'a>(&'a self, b: &'a DagBinder<'a>) -> impl Fn(Slot, &[Span], &[u32]) -> Result<Operation> + 'a {
        move |slot, views, scalars| {
            let p = self.programs.get(slot).ok_or("missing program")?;
            Ok(Operation::Tpc(self.launch_with_scalars(b, slot, &p.args_with_scalars(views, scalars)?, scalars)?))
        }
    }

    pub(crate) fn launch(&self, b: &DagBinder<'_>, i: Slot, args: &[Tensor]) -> Result<Launch> {
        let p = self
            .programs
            .get(i)
            .ok_or_else(|| Error::from("missing program"))?;
        self.launch_with_scalars(b, i, args, p.sig.scalars)
    }

    /// A call of a pinned launch (see [`Texts::load_pinned`]).
    pub(crate) fn launch_pinned(&self, b: &DagBinder<'_>, i: Slot, args: &[Tensor], scalars: &[u32]) -> Result<Launch> {
        let (k, h, space) = self.pinned.get(i).ok_or("missing pinned program")?;
        Ok(b.tpc_launch(*h, k, args, scalars, *space, Cache::Prefetch)?)
    }

    pub(crate) fn launch_with_scalars(
        &self,
        b: &DagBinder<'_>,
        i: Slot,
        args: &[Tensor],
        scalars: &[u32],
    ) -> Result<Launch> {
        let p = self
            .programs
            .get(i)
            .ok_or_else(|| Error::from("missing program"))?;
        b.tpc_launch(
            self.handles[i],
            &self.code[i],
            args,
            scalars,
            p.sig.space,
            Cache::Prefetch,
        )
        .map_err(|e| format!("bind {}: {e}", p.file).into())
    }
}

/// One kernel text that takes its geometry from each launch: the pin, the operand kinds and the
/// contract every launch is checked against before it is staged.
pub(crate) struct TableKernel {
    pub(crate) file: &'static str,
    pub(crate) pin: [u8; 48],
    pub(crate) operands: &'static [Operand],
    pub(crate) scalars: usize,
    pub(crate) validate:
        fn(&[Tensor], &[u32], &IndexSpace) -> std::result::Result<(), PacketError>,
}

impl TableKernel {
    fn spec(&self) -> KernelSpec<'static> {
        KernelSpec {
            text_sha384: self.pin,
            operands: self.operands,
            scalar_words: self.scalars,
            validate: self.validate,
        }
    }

    fn authenticate<'a>(&self, blob: &'a [u8]) -> Result<Authenticated<'a>> {
        self.spec()
            .authenticate(Kernel::elf(blob, ".text")?)
            .map_err(|e| format!("authenticate {}: {e}", self.file).into())
    }
}

/// The files of a kernel table, read from one directory and authenticated.
pub(crate) struct TableTexts {
    defs: &'static [TableKernel],
    files: Vec<Vec<u8>>,
}

impl TableTexts {
    pub(crate) fn load(defs: &'static [TableKernel], dir: &Path) -> Result<Self> {
        let mut files = Vec::with_capacity(defs.len());
        for def in defs {
            let bytes = std::fs::read(dir.join(def.file))
                .map_err(|e| format!("load {}: {e}", dir.join(def.file).display()))?;
            if bytes.is_empty() || bytes.len() > 2 << 20 {
                return Err(format!("invalid kernel size of {}", def.file).into());
            }
            def.authenticate(&bytes)?;
            files.push(bytes);
        }
        Ok(Self { defs, files })
    }

    /// Upload the kernels to the card.
    pub(crate) fn stage(&self, session: &mut DagSession) -> Result<TableKernels<'_>> {
        let mut code = Vec::with_capacity(self.defs.len());
        let mut handles = Vec::with_capacity(self.defs.len());
        for (def, file) in self.defs.iter().zip(&self.files) {
            let k = def.authenticate(file)?;
            handles.push(session.stage_kernel(&k)?);
            code.push(k);
        }
        Ok(TableKernels { defs: self.defs, code, handles })
    }
}

/// When objects were requested, check every pin before substituting any H6 text.
#[cfg(test)]
pub(crate) fn host_table<'a>(
    defs: &'static [TableKernel],
    read: Option<&'a TableTexts>,
) -> Result<Vec<Authenticated<'a>>> {
    if read.is_some_and(|r| r.files.len() != defs.len()) {
        return Err("wrong number of kernel files for this table".into());
    }
    defs.iter().enumerate().map(|(i, def)| {
        let real = read.map(|r| def.authenticate(&r.files[i])).transpose()?;
        host_kernel(def.spec(), None, real)
    }).collect()
}

/// The staged kernels of a table in one session.
pub(crate) struct TableKernels<'k> {
    defs: &'static [TableKernel],
    code: Vec<Authenticated<'k>>,
    handles: Vec<StagedKernel>,
}

impl TableKernels<'_> {
    /// Bind one launch. `views` are the kernel's tensors in order, each a span with its
    /// dense dimensions.
    pub(crate) fn launch(
        &self,
        b: &DagBinder<'_>,
        kernel: usize,
        views: &[(Span, &[u32])],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<Launch> {
        let file = self.defs[kernel].file;
        let tensors = views
            .iter()
            .map(|&(span, dims)| Tensor::dense(span, dims))
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(|e| format!("{file}: {e}"))?;
        self.launch_tensors(b, kernel, &tensors, scalars, space)
    }

    /// [`Self::launch`] with the kernel's tensors already built.
    pub(crate) fn launch_tensors(
        &self,
        b: &DagBinder<'_>,
        kernel: usize,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
    ) -> Result<Launch> {
        let file = self.defs[kernel].file;
        b.tpc_launch(self.handles[kernel], &self.code[kernel], tensors, scalars, space, Cache::Prefetch)
            .map_err(|e| format!("bind {file}: {e}").into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::{
        arena::Arena,
        tpc::Element::{Bf16, F32},
    };

    const ZERO_PIN: [u8; 48] = pin(
        "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c2d2e2f",
    );

    #[test]
    fn pin_decodes_96_hex_chars() {
        for (i, &b) in ZERO_PIN.iter().enumerate() {
            assert_eq!(b, i as u8);
        }
    }

    #[test]
    fn space_builds_valid_index_space() {
        let sp = space([48, 1, 1, 1, 1], [2, 1, 1, 1, 1]);
        assert_eq!(sp.base, [0; 5]);
        assert_eq!(sp.grid, [48, 1, 1, 1, 1]);
        assert_eq!(sp.box_size, [2, 1, 1, 1, 1]);
        assert_eq!(sp.first_tpc, 0);
    }

    #[test]
    fn signature_validates_dense_non_overlapping_operands() {
        let prog = signature!(
            "test_kernel.o",
            ZERO_PIN,
            space([24, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
            [42],
            Input(Bf16) => [128, 2],
            Input(Bf16) => [128, 2],
            Output(F32) => [128, 2]
        );
        let slab = Arena::hbm(0x1001_6000_8000_0000, 1 << 20).unwrap().backing();
        let a = slab.subspan(0, 512).unwrap();
        let b = slab.subspan(512, 512).unwrap();
        let out = slab.subspan(1024, 1024).unwrap();

        // Distinct non-overlapping spans pass.
        let tensors = prog.args(&[a, b, out]).unwrap();
        assert_eq!(tensors.len(), 3);

        // Two inputs may alias each other.
        assert!(prog.args(&[a, a, out]).is_ok());

        // Output overlapping an input must be rejected.
        let overlap_out = slab.subspan(0, 1024).unwrap();
        assert!(prog.args(&[a, b, overlap_out]).is_err());

        // Wrong byte length must be rejected.
        let short_a = slab.subspan(0, 256).unwrap();
        assert!(prog.args(&[short_a, b, out]).is_err());

        // Wrong view count must be rejected.
        assert!(prog.args(&[a, b]).is_err());
        assert!(prog.args(&[a, b, out, a]).is_err());

        // Unaligned address must be rejected.
        let unaligned_a = slab.subspan(64, 512).unwrap();
        assert!(prog.args(&[unaligned_a, b, out]).is_err());

        // Mismatched scalars or index space must be rejected directly.
        assert_eq!(
            prog.sig.validate(&tensors, &[99], &prog.sig.space),
            Err(PacketError::Job)
        );
        let other_space = space([12, 1, 1, 1, 1], [1, 1, 1, 1, 1]);
        assert_eq!(
            prog.sig.validate(&tensors, &[42], &other_space),
            Err(PacketError::Job)
        );
    }

    #[test]
    fn an_extent_dimension_takes_the_views_size_within_its_bound() {
        let prog = signature!(
            "test_extent.o",
            ZERO_PIN,
            space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
            [],
            Input(F32) => [16, extent(4)],
            Output(F32) => [16]
        );
        let slab = Arena::hbm(0x1001_6000_8000_0000, 1 << 20).unwrap().backing();
        let out = slab.subspan(4096, 64).unwrap();
        for n in 1..=4u64 {
            let inp = slab.subspan(0, 64 * n).unwrap();
            let args = prog.args(&[inp, out]).unwrap();
            assert_eq!(args[0], Tensor::dense(inp, &[16, n as u32]).unwrap());
            assert!(dims_match(prog.sig.dims[0], &[16, n as u32]));
        }
        // past the bound, not a whole row, or empty
        for bytes in [64 * 5, 96, 0] {
            assert!(prog.args(&[slab.subspan(0, bytes).unwrap_or(out), out]).is_err() || bytes == 0);
        }
        assert!(!dims_match(prog.sig.dims[0], &[16, 5]) && !dims_match(prog.sig.dims[0], &[16, 0]));
        assert!(!dims_match(prog.sig.dims[0], &[8, 2]) && !dims_match(prog.sig.dims[0], &[16]));
        assert_eq!(resolve(&[16, extent(4)], F32, 64 * 3), Some(vec![16, 3]));
        assert_eq!(resolve(&[extent(4), extent(4)], F32, 64), None, "one extent per operand");
    }

    #[test]
    fn validate_rejects_overlapping_outputs() {
        let prog = signature!(
            "test_two_out.o",
            ZERO_PIN,
            space([1, 1, 1, 1, 1], [1, 1, 1, 1, 1]),
            [],
            Input(F32) => [64],
            Output(F32) => [64],
            Output(F32) => [64]
        );
        let slab = Arena::hbm(0x1001_6000_8000_0000, 1 << 20).unwrap().backing();
        let inp = slab.subspan(0, 256).unwrap();
        let out0 = slab.subspan(256, 256).unwrap();
        let out1 = slab.subspan(512, 256).unwrap();
        assert!(prog.args(&[inp, out0, out1]).is_ok());
        assert!(prog.args(&[inp, out0, out0]).is_err());
    }
}

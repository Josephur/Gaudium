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
        Authenticated, Cache, Element, IndexSpace, KernelSpec, Launch, Operand, Tensor, U32Slice,
    },
};
use super::direct_windows::{Order, Text, Windows};
use std::{
    collections::{btree_map::Entry, BTreeMap},
    path::Path,
};

use Operand::{Input, Output};

/// Store a load-time signature in the process-lifetime kernel catalog. Just as
/// for a boxed slice, discard spare capacity before retaining the elements.
pub(crate) fn leak_slice<T: 'static>(mut values: Vec<T>) -> &'static [T] {
    values.shrink_to_fit();
    values.leak()
}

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

/// Checks the text of the kernel object `file` against `spec`, with the slot words it writes if it
/// publishes routes. Every kernel read from the `--kernels` directory is admitted here.
///
/// The SDK alone decides. It answers a text of another digest with the same error as a contract it
/// cannot launch, and looks at the slot words before the digest. So after such a refusal the digest is
/// taken again, and a mismatch is told beside the SDK's reason, never in its place: both can be wrong.
pub(crate) fn admit<'a>(
    file: &str,
    spec: KernelSpec<'a>,
    kernel: Kernel<'a>,
    words: Option<U32Slice>,
) -> std::result::Result<Authenticated<'a>, String> {
    let (text, pinned) = (kernel.text(), spec.text_sha384);
    match words {
        Some(words) => spec.authenticate_u32_slice(kernel, words),
        None => spec.authenticate(kernel),
    }
    .map_err(|e| {
        let found = g2cf_proto::crypto::sha384(text);
        if !matches!(e, PacketError::Job) || found == pinned {
            return format!("authenticate {file}: {e}");
        }
        let hex = |digest: [u8; 48]| digest.iter().map(|b| format!("{b:02x}")).collect::<String>();
        format!(
            "authenticate {file}: the .text of this kernel object does not match the pin compiled into this \
             engine (.text SHA-384 {}, pinned {}). The SDK refused it with: {e}. The engine and its kernels must come from the same source: \
             run `make -C kernels` with the supported Gaudi SDK in the source tree of this engine and pass its \
             output as --kernels. For a changed kernel, first update its pin in that source, then build both \
             the engine and the kernels again. If the SDK still refuses a kernel that matches its pin, \
             check the launch contract and whether the SDK excludes that instruction text",
            hex(found),
            hex(pinned),
        )
    })
}

/// [`admit`] for the bytes of an object file.
pub(crate) fn admit_object<'a>(
    file: &str,
    spec: KernelSpec<'a>,
    object: &'a [u8],
    words: Option<U32Slice>,
) -> std::result::Result<Authenticated<'a>, String> {
    let kernel = Kernel::elf(object, ".text")
        .map_err(|e| format!("authenticate {file}: not a kernel object with one usable .text section: {e}"))?;
    admit(file, spec, kernel, words)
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
// TODO(proof #1217): a resolved operand is dense, holds exactly the view's bytes, and its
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
// TODO(proof #1217): a tensor addresses no element outside its span, and the blocks of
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
    // TODO(proof #1217): every touched byte belongs to an exact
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
        Ok(admit_object(self.file, self.spec, blob, None)?)
    }
}

/// Bind host-only launches against the real operands, scalar count, word slices and validator.
/// Only a session installs the H6 tables. Where those are needed or no objects were supplied,
/// use one empty instruction bundle. This cannot check instructions or code size.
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

// TODO(proof #1217): Whole boxes cover every point once in a single SDK round.
pub(crate) const fn grid([x, y]: [u32; 2], width: u32) -> IndexSpace {
    assert!(x > 0 && y > 0 && width > 0 && x.is_multiple_of(width) && x / width <= 24 / y);
    IndexSpace {
        grid: [x, y, 1, 1, 1],
        box_size: [width, 1, 1, 1, 1],
        ..ONE
    }
}

// TODO(proof #1217): Whole boxes cover every point once in a single SDK round.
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
// TODO(proof #1217): the boxes cover every point once, at most one box per core. Only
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
pub struct Pinned {
    pub file: &'static str,
    pub spec: KernelSpec<'static>,
    pub scalars: &'static [u32],
    pub space: IndexSpace,
}

/// An object, the build that some launches take in its place, and the digest of that build's text.
pub(crate) type Build = (&'static str, &'static str, [u8; 48]);

impl Pinned {
    pub(crate) fn authenticate(self, blob: &[u8], words: Option<U32Slice>) -> Result<Authenticated<'_>> {
        Ok(admit_object(self.file, self.spec, blob, words)?)
    }

    /// The program with its object replaced by the build `builds` has for it, if any.
    // TODO(proof #1217): a build replaces the file and its digest together, never the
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

pub(crate) struct Texts {
    pub(crate) programs: Vec<Program>,
    pub(crate) files: BTreeMap<&'static str, Vec<u8>>,
    slots: BTreeMap<(&'static str, usize), Slot>,
    /// Launches whose scalars change from call to call, by [`Texts::load_pinned`].
    pub(crate) pinned: Vec<(Pinned, Option<U32Slice>)>,
    /// Take the programs without reading their objects: a lowering to compare or to count, never
    /// to stage.
    pub(crate) unread: bool,
}

pub(crate) struct Bound<'k> {
    code: Vec<Authenticated<'k>>,
    handles: Vec<StagedKernel>,
    pub(crate) programs: &'k [Program],
    pinned: Vec<(Authenticated<'k>, StagedKernel, IndexSpace)>,
    /// The objects of `pinned`, to name its launches in a trace.
    pub(crate) pinned_files: Vec<&'static str>,
    #[cfg(feature = "rapid-family")]
    pinned_defs: &'k [(Pinned, Option<U32Slice>)],
}

impl Texts {
    pub(crate) fn new() -> Self {
        Self {
            programs: vec![],
            files: BTreeMap::new(),
            slots: BTreeMap::new(),
            pinned: vec![],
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
        #[cfg(feature = "rapid-family")]
        super::rapid_family::register_kernel(p.file, p.spec, None);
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
    // TODO(proof #1217): two launches share a slot only with one text, one check, one
    // index space and one published extent.
    pub(crate) fn load_pinned(&mut self, p: Pinned, words: Option<U32Slice>, path: &Path) -> Result<Slot> {
        if let Some(slot) = self.slot(p, words) {
            return Ok(slot);
        }
        if !self.unread {
            p.authenticate(self.object(p.file, path)?, words)?;
            #[cfg(feature = "rapid-family")]
            super::rapid_family::register_kernel(p.file, p.spec, words);
        }
        self.pinned.push((p, words));
        Ok(self.pinned.len() - 1)
    }

    /// The instruction windows of these kernels, as if one program launched all of them in the order of the
    /// table.
    pub(crate) fn windows(&self) -> Result<Windows> {
        let mut order = Order::default();
        order.program(self.programs.iter().map(|p| (p.spec.text_sha384, p.sig.space)))?;
        Windows::pack(&self.kernels()?, &order)
    }

    /// Every text of the table, each once: what [`Windows::pack`] places.
    pub(crate) fn kernels(&self) -> Result<BTreeMap<Text, Authenticated<'_>>> {
        let mut out = BTreeMap::new();
        for p in &self.programs {
            if let Entry::Vacant(e) = out.entry(p.spec.text_sha384) {
                e.insert(p.authenticate(&self.files[p.file])?);
            }
        }
        for &(p, words) in &self.pinned {
            if let Entry::Vacant(e) = out.entry(p.spec.text_sha384) {
                e.insert(p.authenticate(&self.files[p.file], words)?);
            }
        }
        Ok(out)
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
            pinned_files: self.pinned.iter().map(|(p, _)| p.file).collect(),
            #[cfg(feature = "rapid-family")]
            pinned_defs: &self.pinned,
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
        #[cfg(feature = "rapid-family")]
        {
            let (p, words) = self.pinned_defs.get(i).ok_or("missing pinned program")?;
            let launch = if let Some(code) = super::rapid_family::active_kernel(p.file) {
                let spec = KernelSpec {
                    text_sha384: code.pin,
                    ..p.spec
                };
                let auth = admit_object(p.file, spec, &code.elf, *words)?;
                let l = b.tpc_launch(code.handle, &auth, args, scalars, *space, Cache::Prefetch)?;
                super::rapid_family::note_kernel_bind(p.file, code.pin, true);
                l
            } else {
                let l = b.tpc_launch(*h, k, args, scalars, *space, Cache::Prefetch)?;
                super::rapid_family::note_kernel_bind(p.file, p.spec.text_sha384, false);
                l
            };
            super::rapid_family::record_tpc_launch(&launch, p.file, p.spec, *words, args, scalars, *space);
            return Ok(launch);
        }
        #[cfg(not(feature = "rapid-family"))]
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
        #[cfg(feature = "rapid-family")]
        {
            let launch = if let Some(code) = super::rapid_family::active_kernel(p.file) {
                let spec = KernelSpec {
                    text_sha384: code.pin,
                    ..p.spec
                };
                let auth = admit_object(p.file, spec, &code.elf, None)?;
                let l = b
                    .tpc_launch(
                        code.handle,
                        &auth,
                        args,
                        scalars,
                        p.sig.space,
                        Cache::Prefetch,
                    )
                    .map_err(|e| Error::from(format!("bind {}: {e}", p.file)))?;
                super::rapid_family::note_kernel_bind(p.file, code.pin, true);
                l
            } else {
                let l = b
                    .tpc_launch(
                        self.handles[i],
                        &self.code[i],
                        args,
                        scalars,
                        p.sig.space,
                        Cache::Prefetch,
                    )
                    .map_err(|e| Error::from(format!("bind {}: {e}", p.file)))?;
                super::rapid_family::note_kernel_bind(p.file, p.spec.text_sha384, false);
                l
            };
            super::rapid_family::record_tpc_launch(
                &launch,
                p.file,
                p.spec,
                None,
                args,
                scalars,
                p.sig.space,
            );
            return Ok(launch);
        }
        #[cfg(not(feature = "rapid-family"))]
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
        Ok(admit_object(self.file, self.spec(), blob, None)?)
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
            #[cfg(feature = "rapid-family")]
            super::rapid_family::register_kernel(def.file, def.spec(), None);
            files.push(bytes);
        }
        Ok(Self { defs, files })
    }

    /// Upload the kernels to the card.
    pub(crate) fn stage(&self, session: &mut DagSession) -> Result<TableKernels<'_>> {
        let handles = self.code()?.iter().map(|k| Ok(session.stage_kernel(k)?)).collect::<Result<_>>()?;
        self.staged(handles)
    }

    fn code(&self) -> Result<Vec<Authenticated<'_>>> {
        self.defs.iter().zip(&self.files).map(|(def, file)| def.authenticate(file)).collect()
    }

    /// The kernels that an earlier [`Self::stage`] of these files put on the card, as `handles`.
    // TODO(proof #1217): every handle is of the kernel in its place of the table, or a launch refuses it.
    pub(crate) fn staged(&self, handles: Vec<StagedKernel>) -> Result<TableKernels<'_>> {
        if handles.len() != self.defs.len() {
            return Err("staged kernels of another table".into());
        }
        Ok(TableKernels { defs: self.defs, code: self.code()?, handles })
    }
}

/// When objects were requested, check every pin before substituting any H6 text.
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
    /// The kernels of `defs` on no card.
    #[cfg(test)]
    pub(crate) fn on_host(defs: &'static [TableKernel]) -> Self {
        Self { defs, code: vec![], handles: vec![] }
    }

    /// Where the kernels are on the card, for [`TableTexts::staged`].
    pub(crate) fn handles(&self) -> Vec<StagedKernel> {
        self.handles.clone()
    }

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
        #[cfg(feature = "rapid-family")]
        {
            let def = &self.defs[kernel];
            let spec_orig = def.spec();
            let launch = if let Some(code) = super::rapid_family::active_kernel(file) {
                let spec = KernelSpec {
                    text_sha384: code.pin,
                    ..spec_orig
                };
                let auth = admit_object(file, spec, &code.elf, None)?;
                let l = b
                    .tpc_launch(code.handle, &auth, tensors, scalars, space, Cache::Prefetch)
                    .map_err(|e| Error::from(format!("bind {file}: {e}")))?;
                super::rapid_family::note_kernel_bind(file, code.pin, true);
                l
            } else {
                let l = b
                    .tpc_launch(
                        self.handles[kernel],
                        &self.code[kernel],
                        tensors,
                        scalars,
                        space,
                        Cache::Prefetch,
                    )
                    .map_err(|e| Error::from(format!("bind {file}: {e}")))?;
                super::rapid_family::note_kernel_bind(file, def.pin, false);
                l
            };
            super::rapid_family::record_tpc_launch(
                &launch, file, spec_orig, None, tensors, scalars, space,
            );
            return Ok(launch);
        }
        #[cfg(not(feature = "rapid-family"))]
        b.tpc_launch(self.handles[kernel], &self.code[kernel], tensors, scalars, space, Cache::Prefetch)
            .map_err(|e| format!("bind {file}: {e}").into())
    }
}

/// Kernel objects for host tests of the loaders.
#[cfg(test)]
pub(crate) mod fixtures {
    /// A 32-bit little-endian object with `text` as its only executable section.
    pub(crate) fn object_of(text: &[u8]) -> Vec<u8> {
        const HEADER: usize = 52;
        const NAMES: &[u8] = b"\0.text\0.names\0";
        let names = HEADER + text.len();
        let table = (names + NAMES.len()).next_multiple_of(4);
        let mut out = vec![0; HEADER];
        out[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        let half = |out: &mut [u8], at: usize, v: u16| out[at..at + 2].copy_from_slice(&v.to_le_bytes());
        half(&mut out, 16, 1); // relocatable
        half(&mut out, 18, 3); // the SDK marks its objects EM_386
        half(&mut out, 20, 1);
        out[32..36].copy_from_slice(&(table as u32).to_le_bytes());
        for (at, v) in [(40, HEADER as u16), (46, 40), (48, 3), (50, 2)] {
            half(&mut out, at, v);
        }
        out.extend_from_slice(text);
        out.extend_from_slice(NAMES);
        out.resize(table, 0);
        // Name, type, flags, address, offset, size, link, info, alignment and entry size.
        for section in [
            [0; 10],
            [1, 1, 6, 0, HEADER as u32, text.len() as u32, 0, 0, 4, 0],
            [7, 3, 0, 0, names as u32, NAMES.len() as u32, 0, 0, 1, 0],
        ] {
            out.extend(section.iter().flat_map(|w: &u32| w.to_le_bytes()));
        }
        out
    }

    /// Whether `why` names `file` as a kernel whose text is not the pinned one.
    pub(crate) fn is_pin_mismatch(why: &str, file: &str) -> bool {
        why.starts_with(&format!("authenticate {file}: the .text of this kernel object does not match the pin compiled into this engine"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::fixtures::{is_pin_mismatch, object_of};
    use g2cf_exec::{
        arena::Arena,
        tpc::Element::{Bf16, F32, U32},
    };

    const TEXT: [u8; 32] = [0; 32];
    /// A contract for `text` with one operand, which no launch of these tests uses.
    fn contract(text: &[u8], operands: &'static [Operand]) -> KernelSpec<'static> {
        KernelSpec { text_sha384: g2cf_proto::crypto::sha384(text), operands, scalar_words: 1, validate: |_, _, _| Ok(()) }
    }
    const WORDS: U32Slice = U32Slice { output: 0, offset_scalar: 0, words: 1 };

    #[test]
    fn another_text_is_refused_with_its_file_both_digests_and_the_way_out() {
        let (good, other) = (contract(&TEXT, &[Output(U32)]), object_of(&[1; 32]));
        for words in [None, Some(WORDS)] {
            assert!(admit_object("some_kernel.o", good, &object_of(&TEXT), words).is_ok());
            let why = admit_object("some_kernel.o", good, &other, words).err().unwrap();
            assert!(is_pin_mismatch(&why, "some_kernel.o"), "{why}");
            let hex = |text: &[u8]| g2cf_proto::crypto::sha384(text).iter().map(|b| format!("{b:02x}")).collect::<String>();
            assert!(why.contains(&format!("(.text SHA-384 {}, pinned {})", hex(&[1; 32]), hex(&TEXT))), "{why}");
            for part in ["make -C kernels", "--kernels", "update its pin"] {
                assert!(why.contains(part), "{part}: {why}");
            }
            assert!(why.contains(&format!("The SDK refused it with: {}.", PacketError::Job)), "{why}");
            assert!(why.contains("check the launch contract and whether the SDK excludes that instruction text"), "{why}");
        }
    }

    #[test]
    fn a_wrong_text_does_not_hide_a_wrong_contract() {
        // The SDK refuses these slot words before it looks at the digest. Both faults are told.
        let bad = contract(&TEXT, &[Output(F32)]);
        let why = admit_object("some_kernel.o", bad, &object_of(&[1; 32]), Some(WORDS)).err().unwrap();
        assert!(is_pin_mismatch(&why, "some_kernel.o"), "{why}");
        assert!(why.contains(&PacketError::Job.to_string()), "{why}");
        // The right text alone does not help, and the refusal that is left speaks of no pin.
        let why = admit_object("some_kernel.o", bad, &object_of(&TEXT), Some(WORDS)).err().unwrap();
        assert_eq!(why, format!("authenticate some_kernel.o: {}", PacketError::Job));
    }

    #[test]
    fn a_refusal_for_another_reason_keeps_that_reason() {
        let object = object_of(&TEXT);
        let refused = |spec, object: &[u8], words| admit_object("some_kernel.o", spec, object, words).err().unwrap();
        // The pinned text under contracts that the SDK refuses, one of them with the error of a wrong text.
        let why = refused(contract(&TEXT, &[Output(F32)]), &object, Some(WORDS));
        assert_eq!(why, format!("authenticate some_kernel.o: {}", PacketError::Job));
        let why = refused(contract(&TEXT, &[]), &object, None);
        assert_eq!(why, format!("authenticate some_kernel.o: {}", PacketError::Length));
        // A text that is no whole number of instructions is malformed before it is another one.
        let why = refused(contract(&TEXT, &[Output(U32)]), &object_of(&[0; 36]), None);
        assert_eq!(why, format!("authenticate some_kernel.o: {}", PacketError::Length));
        // Files that hold no text to compare.
        for bad in [&b"not an object"[..], &object[..object.len() - 1], &object_of(&[])] {
            let why = refused(contract(&TEXT, &[Output(U32)]), bad, None);
            assert!(why.starts_with("authenticate some_kernel.o: not a kernel object"), "{why}");
            assert!(!is_pin_mismatch(&why, "some_kernel.o"), "{why}");
        }
    }

    #[test]
    fn every_shared_loader_names_the_kernel_of_another_build() {
        static TABLE: [TableKernel; 1] = [TableKernel {
            file: "third_kernel.o",
            pin: ZERO_PIN,
            operands: &[Output(F32)],
            scalars: 0,
            validate: |_, _, _| Ok(()),
        }];
        let dir = crate::gguf::tests::temp_dir("abi-pins");
        for file in ["first_kernel.o", "second_kernel.o", "third_kernel.o"] {
            std::fs::write(dir.join(file), object_of(&TEXT)).unwrap();
        }
        let program = signature!("first_kernel.o", ZERO_PIN, ONE, [], Output(F32) => [64]);
        let pinned = Pinned { file: "second_kernel.o", spec: program.spec, scalars: &[], space: ONE };
        let mut texts = Texts::new();
        let refused = [
            ("first_kernel.o", texts.load(program, &dir).err().unwrap()),
            ("second_kernel.o", texts.load_pinned(pinned, None, &dir).err().unwrap()),
            ("third_kernel.o", TableTexts::load(&TABLE, &dir).err().unwrap()),
        ];
        // Nothing of a refused kernel is left to stage.
        assert!(texts.programs.is_empty() && texts.pinned.is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
        for (file, why) in refused {
            assert!(is_pin_mismatch(&why.to_string(), file), "{why}");
        }
    }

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

//! Shared Direct-SCAL TPC ABI validation, tensor building, and kernel staging.
//!
//! Each authorized text is tied to a concrete set of dimensions, operands,
//! index-space partitions and scalar words before any kernel is staged.
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    kernel::Kernel,
    packets::PacketError,
    runtime::dag::{DagBinder, StagedKernel},
    tpc::{Authenticated, Cache, Element, IndexSpace, KernelSpec, Launch, Operand, Tensor},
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

impl Sig {
    // TODO(rusty-bends-overhaul): every touched byte belongs to an exact
    // dense operand and no write aliases another live input or output.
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
pub(crate) struct Program {
    pub(crate) file: &'static str,
    pub(crate) spec: KernelSpec<'static>,
    pub(crate) sig: &'static Sig,
}

impl Program {
    pub(crate) fn args(self, views: &[Span]) -> Result<Vec<Tensor>> {
        self.args_with_scalars(views, self.sig.scalars)
    }

    pub(crate) fn args_with_scalars(self, views: &[Span], scalars: &[u32]) -> Result<Vec<Tensor>> {
        let args = views
            .iter()
            .zip(self.sig.dims)
            .map(|(&part, dims)| Tensor::dense(part, dims))
            .collect::<std::result::Result<Vec<_>, _>>()?;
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

    pub(crate) fn authenticate(self, blob: &[u8]) -> Result<Authenticated<'_>> {
        self.spec
            .authenticate(Kernel::elf(blob, ".text")?)
            .map_err(|e| format!("authenticate {}: {e}", self.file).into())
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

pub(crate) struct Texts {
    pub(crate) programs: Vec<Program>,
    pub(crate) files: BTreeMap<&'static str, Vec<u8>>,
    slots: BTreeMap<(&'static str, usize), Slot>,
}

pub(crate) struct Bound<'k> {
    code: Vec<Authenticated<'k>>,
    handles: Vec<StagedKernel>,
    programs: &'k [Program],
}

impl Texts {
    pub(crate) fn new() -> Self {
        Self {
            programs: vec![],
            files: BTreeMap::new(),
            slots: BTreeMap::new(),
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

    pub(crate) fn stage<'a>(
        &'a self,
        mut register: impl FnMut(
            Program,
            Authenticated<'a>,
        ) -> Result<(StagedKernel, Authenticated<'a>)>,
    ) -> Result<Bound<'a>> {
        let mut code = vec![];
        let mut handles = vec![];
        for &p in &self.programs {
            let k = p.authenticate(&self.files[p.file])?;
            let (h, k) = register(p, k)?;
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
    pub(crate) fn launch(&self, b: &DagBinder<'_>, i: Slot, args: &[Tensor]) -> Result<Launch> {
        let p = self
            .programs
            .get(i)
            .ok_or_else(|| Error::from("missing program"))?;
        self.launch_with_scalars(b, i, args, p.sig.scalars)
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

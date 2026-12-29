//! Dense, statically pinned TPC programs for the one-token path.
use super::Program;
use g2cf_exec::{
    arena::CACHE_LINE,
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32, I32, U32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor,
    },
};

// Keep pins readable as the SHA-384 of the entire executable .text section.
// Decode literals at compile time, independently of the object being loaded.
pub(super) use crate::engine::direct_abi::{grid, pin};

pub(super) struct Signature {
    operands: &'static [Operand],
    dims: &'static [&'static [u32]],
    scalars: &'static [u32],
    space: IndexSpace,
}

// The tables must outlive the program. Name their storage explicitly so
// neither frontend needs to promote temporary nested arrays in macro calls.
macro_rules! signature {
    ($operands:expr, $dims:expr, $scalars:expr, $space:expr $(,)?) => {{
        const OPERANDS: &[g2cf_exec::tpc::Operand] = $operands;
        const DIMS: &[&[u32]] = $dims;
        const SCALARS: &[u32] = $scalars;
        $crate::engine::qwen4::direct::abi::Signature::new(OPERANDS, DIMS, SCALARS, $space)
    }};
}
pub(super) use signature;

impl Signature {
    pub(super) const fn new(
        operands: &'static [Operand],
        dims: &'static [&'static [u32]],
        scalars: &'static [u32],
        space: IndexSpace,
    ) -> Self {
        assert!(operands.len() == dims.len());
        Self {
            operands,
            dims,
            scalars,
            space,
        }
    }

    pub(super) fn program(
        &self,
        file: &'static str,
        text_sha384: [u8; 48],
        validate: fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), PacketError>,
    ) -> Program {
        Program {
            file,
            spec: KernelSpec {
                text_sha384,
                operands: self.operands,
                scalar_words: self.scalars.len(),
                validate,
            },
            scalars: self.scalars,
            space: self.space,
        }
    }

    // TODO(rusty-bends-overhaul): Each pinned program accepts only its exact dense views, scalar words and partition.
    pub(super) fn check(
        &self,
        args: &[Tensor],
        scalars: &[u32],
        space: &IndexSpace,
    ) -> Result<(), PacketError> {
        if args.len() != self.operands.len() || scalars != self.scalars || *space != self.space {
            return Err(PacketError::Job);
        }
        check_views(args, self.operands, self.dims)
    }
}

pub(super) fn check_views(
    args: &[Tensor],
    operands: &[Operand],
    dims: &[&[u32]],
) -> Result<(), PacketError> {
    if args.len() != operands.len() || args.len() != dims.len() {
        return Err(PacketError::Job);
    }
    for ((arg, op), dims) in args.iter().zip(operands).zip(dims) {
        let bytes = match op {
            Input(Fp8_143) | Output(Fp8_143) => 1,
            Input(Bf16) | Output(Bf16) => 2,
            Input(I32 | U32 | F32) | Output(I32 | U32 | F32) => 4,
            _ => return Err(PacketError::Job),
        };
        if !arg.buffer.address().is_multiple_of(CACHE_LINE)
            || *arg != Tensor::dense(arg.buffer, dims)?
            || arg.buffer.bytes() != bytes * dims.iter().copied().map(u64::from).product::<u64>()
        {
            return Err(PacketError::Job);
        }
    }
    // In mode 0 both score and select bind cursor_big, one word like the cursor, to cursor.
    if matches!(operands, [Input(F32), Input(I32), Input(I32), ..]) && dims[1] == dims[2] && args[1] != args[2] {
        return Err(PacketError::Job);
    }
    Ok(())
}

// The SDK takes a plain function pointer. A local constant gives each
// validator its own signature and keeps descriptors and checks in sync.
macro_rules! program {
    ($file:expr, $hash:expr, $space:expr, $scalars:expr,
     $($op:expr => $dims:expr),+ $(,)?) => {{
        const ABI: super::abi::Signature = super::abi::signature!(
            &[$($op),+], &[$(&$dims),+], &$scalars, $space,
        );
        ABI.program($file, const { super::abi::pin($hash) },
            |args, scalars, space| ABI.check(args, scalars, space))
    }};
}
pub(super) use program;

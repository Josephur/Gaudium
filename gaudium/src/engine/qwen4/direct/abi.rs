//! Dense, statically pinned TPC programs for the one-token path.
use super::{experts::ONE, Program};
use g2cf_exec::{
    arena::CACHE_LINE,
    packets::PacketError,
    tpc::{
        Element::{Bf16, F32, I32, U32},
        IndexSpace, KernelSpec, Operand,
        Operand::{Input, Output},
        Tensor,
    },
};

// Keep pins readable as the SHA-384 of the entire executable .text section.
// Decode literals at compile time, independently of the object being loaded.
pub(super) const fn pin(mut hex: &str) -> [u8; 48] {
    assert!(hex.len() == 96);
    let mut bytes = [0; 48];
    let mut i = 0;
    while i < bytes.len() {
        let (pair, rest) = hex.split_at(2);
        bytes[i] = match u8::from_str_radix(pair, 16) {
            Ok(value) => value,
            Err(_) => panic!("invalid SHA-384 pin"),
        };
        hex = rest;
        i += 1;
    }
    bytes
}

// TODO(rusty-bends-overhaul): Whole boxes cover every point once in a single SDK round.
pub(super) const fn grid([x, y]: [u32; 2], width: u32) -> IndexSpace {
    assert!(x > 0 && y > 0 && width > 0 && x.is_multiple_of(width) && x / width <= 24 / y);
    IndexSpace {
        grid: [x, y, 1, 1, 1],
        box_size: [width, 1, 1, 1, 1],
        ..ONE
    }
}

pub(super) struct Signature {
    operands: &'static [Operand],
    dims: &'static [&'static [u32]],
    scalars: &'static [u32],
    space: IndexSpace,
}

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
        &'static self,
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
    // In mode 0 both score and select bind cursor_big to cursor.
    if matches!(operands, [Input(F32), Input(I32), Input(I32), ..]) && args[1] != args[2] {
        return Err(PacketError::Job);
    }
    Ok(())
}

// The SDK takes a plain function pointer. A local constant gives each
// validator its own signature and keeps descriptors and checks in sync.
macro_rules! program {
    ($file:literal, $hash:literal, $space:expr, $scalars:expr,
     $($op:expr => $dims:expr),+ $(,)?) => {{
        const ABI: super::abi::Signature = super::abi::Signature::new(
            &[$($op),+], &[$(&$dims),+], &$scalars, $space,
        );
        ABI.program($file, const { super::abi::pin($hash) },
            |args, scalars, space| ABI.check(args, scalars, space))
    }};
}
pub(super) use program;

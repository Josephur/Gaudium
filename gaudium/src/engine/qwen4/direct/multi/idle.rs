//! The rows of a step of several slots that no lane has: the calls for all rows read them, and nothing
//! of their slot writes them ([`RowsPlan::idle`]). They are zeros (`direct_rows_zero_gaudi2.c`), so no call
//! reads what an earlier launch left, and the SDK takes a read only where the program wrote all of it.
use super::*;
use crate::graph::DataType as SynDataType;
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{Bf16, Fp8_143, F32},
        IndexSpace, KernelSpec,
        Operand::{self, Output},
    },
};

/// The kernels for rows of BF16, FP8 and F32 values: a call may read only what was written in its format.
pub(super) const FILES: [&str; 3] = ["direct_rows_zero_gaudi2.o", "direct_rows_zero_fp8_gaudi2.o", "direct_rows_zero_f32_gaudi2.o"];
const TEXTS: [[u8; 48]; 3] = [
    abi::pin("baf1ca54260f25203b5ffc7cb7b3087d45f76feec7c2d9556dcad85b433d8f5efd3bc1de286d02f3495a085c04f3e172"),
    abi::pin("f6ecd986dc66f726ee04a42b54ac39796ce42e3c1714a511afae6dba25729c13177d793a8e05b339afcc46276058e2a9"),
    abi::pin("fec7d8f792f87c1801a4f28e3081969ae9f958c419c796a2866b0d398441f13380c2e2e9880d9dcd0321404135f31a6b"),
];
const OPS: [&[Operand]; 3] = [&[Output(Bf16)], &[Output(Fp8_143)], &[Output(F32)]];
/// Bytes of a row the kernels see: a row of the residual streams is four of them.
const ROW: u64 = 4096;
const SPACE: IndexSpace = abi::grid([ROW as u32 / 256, 1], 1);

/// Values of such a row in the format.
const fn values(kind: usize) -> u32 {
    ROW as u32 / [2, 1, 4][kind]
}

// TODO(rusty-bends-overhaul): every value of the rows is written once.
fn fits<const KIND: usize>(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([rows], []) = (a, s) else { return Err(PacketError::Job) };
    if rows.size[1] == 0 || *g != SPACE {
        return Err(PacketError::Job);
    }
    abi::check_views(a, OPS[KIND], &[&[values(KIND), rows.size[1]]])
}

/// Zeros in all of `rows`, whose values are of the format `dtype`.
// TODO(rusty-bends-overhaul): in the format the readers of the rows take, and refused for one without a kernel.
fn zeros(rows: Span, dtype: SynDataType) -> Result<Work> {
    if !rows.bytes().is_multiple_of(ROW) {
        return Err("rows without a lane of a broken width".into());
    }
    type Validate = fn(&[Tensor], &[u32], &IndexSpace) -> std::result::Result<(), PacketError>;
    let (kind, validate): (usize, Validate) = match dtype {
        SynDataType::Bf16 => (0, fits::<0>),
        SynDataType::Fp8_143 => (1, fits::<1>),
        SynDataType::Float => (2, fits::<2>),
        other => return Err(format!("no zeros of {other:?} for the rows without a lane").into()),
    };
    let spec = KernelSpec { text_sha384: TEXTS[kind], operands: OPS[kind], scalar_words: 0, validate };
    Work::kernel(Program { file: FILES[kind], spec, scalars: &[], space: SPACE }, vec![Tensor::dense(rows, &[values(kind), u32::try_from(rows.bytes() / ROW)?])?])
}

impl Bound<'_> {
    /// Zeros for the slots without a lane where the node `n` joins the rows of all slots in one tensor
    /// (`None`: it does not, or every slot has a lane).
    // TODO(rusty-bends-overhaul): the rows of every slot without a lane and no other, in each tensor whose
    // rows the slots write.
    pub(super) fn idle_rows(&self, n: &NodeIoView<'_>) -> Result<Option<Work>> {
        if n.guid != "concat" || n.outputs.iter().any(|o| crate::core::lanes::slot_bound(o.name).is_some()) {
            return Ok(None);
        }
        let mut idle = n.inputs.iter().filter(|i| self.p.idle(i.name)).map(|i| self.t(i.name));
        let Some(first) = idle.next().transpose()? else { return Ok(None) };
        let mut end = first.address() + first.bytes();
        for rows in idle {
            let rows = rows?;
            if rows.address() != end {
                return Err(format!("the rows without a lane of {} lie apart", n.name).into());
            }
            end += rows.bytes();
        }
        let joint = n.outputs.first().ok_or("a joint without rows")?;
        let all = self.t(joint.name)?;
        zeros(all.subspan(first.address() - all.address(), end - first.address())?, joint.dtype).map(Some)
    }
}

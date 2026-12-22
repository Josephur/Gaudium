//! Hyper-connection programs across two or four token rows. The kernels,
//! text pins and scalars are those of one row. Every activation gains one
//! dense column per row and the index space one member per row, so a TPC
//! never combines values of different rows.
// Entered by the multi-row planner. Until it adopts them only tests call these.
#![cfg_attr(not(test), allow(dead_code))]
use super::{
    super::{abi::grid, point::rows::Rows, Program},
    bytes, Kind, Node,
};
use crate::synapse::{
    ffi::SynDataType,
    graph::{GraphBuilder, NodeIoView, TensorId},
};
use g2cf_exec::{
    arena::CACHE_LINE,
    packets::PacketError,
    tpc::{IndexSpace, KernelSpec, Tensor, ValidateArgs},
};

/// Row pitch in elements of an injection operand whose rows each own a
/// complete 128-value vector, as the single row does.
pub(in crate::engine::qwen4::direct) const INJECTION_PITCH: u32 = 128;
// Operand 2 of the combine program holds four injection gains per row.
const INJECTION: usize = 2;

impl Kind {
    // Weights keep their shape. All other operands have one column per row.
    fn row_dims(self, rows: Rows) -> Vec<[u32; 2]> {
        let dims = self.dims().iter().enumerate();
        dims.map(|(i, &[width, height])| {
            if self.weight() == Some(i) {
                [width, height]
            } else {
                [width, rows.get()]
            }
        })
        .collect()
    }

    // TODO(rusty-bends-overhaul): One round covers every (member, row) point once with at most 24 boxes.
    fn row_space(self, rows: Rows) -> IndexSpace {
        match (self, rows.get()) {
            // Eight 256-channel members by four rows exceed 24 single boxes.
            (Self::Mix, 4) => grid([8, 4], 2),
            (Self::Mix, 16) => grid([8, 16], 8),
            (Self::Mix, 32) => super::super::replay::boxes([8, 32], [8, 2]),
            (Self::Mix, 64) => super::super::replay::boxes([8, 64], [8, 4]),
            (Self::Mix, 8) => grid([8, 8], 4),
            (Self::Mix, r) => grid([8, r], 1),
            (_, 16) => grid([4, 16], 4),
            (_, 32) => super::super::replay::boxes([4, 32], [4, 2]),
            (_, 64) => super::super::replay::boxes([4, 64], [4, 4]),
            (_, 8) => grid([4, 8], 2),
            (_, r) => grid([4, r], 1),
        }
    }

    // TODO(rusty-bends-overhaul): A row program accepts only whole cache-aligned rows, the one-row scalars and its complete grid.
    fn row_check(
        self,
        rows: Rows,
        args: &[Tensor],
        scalars: &[u32],
        space: &IndexSpace,
    ) -> Result<(), PacketError> {
        let dims = self.row_dims(rows);
        if scalars != self.scalars() || *space != self.row_space(rows) || args.len() != dims.len() {
            return Err(PacketError::Job);
        }
        for (i, (arg, dims)) in args.iter().zip(dims).enumerate() {
            let mut want = Tensor::dense(arg.buffer, &dims)?;
            let mut size = bytes(dims);
            if (self, i, arg.stride[1]) == (Self::Combine, INJECTION, INJECTION_PITCH) {
                want.stride[1] = INJECTION_PITCH;
                size = injection_bytes(rows, INJECTION_PITCH);
            }
            if *arg != want
                || arg.buffer.bytes() != size
                || !arg.buffer.address().is_multiple_of(CACHE_LINE)
            {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    }

    fn row_spec(self, rows: Rows) -> KernelSpec<'static> {
        // The SDK takes a plain function pointer for every contract.
        let validate: ValidateArgs = match (self, rows.get()) {
            (Self::Norm, 2) => |a, s, g| Kind::Norm.row_check(Rows::TWO, a, s, g),
            (Self::Norm, 4) => |a, s, g| Kind::Norm.row_check(Rows::FOUR, a, s, g),
            (Self::Norm, 8) => |a, s, g| Kind::Norm.row_check(Rows::EIGHT, a, s, g),
            (Self::Norm, 16) => |a, s, g| Kind::Norm.row_check(Rows::SIXTEEN, a, s, g),
            (Self::Norm, 32) => |a, s, g| Kind::Norm.row_check(Rows::THIRTY_TWO, a, s, g),
            (Self::Norm, 64) => |a, s, g| Kind::Norm.row_check(Rows::SIXTY_FOUR, a, s, g),
            (Self::Combine, 2) => |a, s, g| Kind::Combine.row_check(Rows::TWO, a, s, g),
            (Self::Combine, 4) => |a, s, g| Kind::Combine.row_check(Rows::FOUR, a, s, g),
            (Self::Combine, 8) => |a, s, g| Kind::Combine.row_check(Rows::EIGHT, a, s, g),
            (Self::Combine, 16) => |a, s, g| Kind::Combine.row_check(Rows::SIXTEEN, a, s, g),
            (Self::Combine, 32) => |a, s, g| Kind::Combine.row_check(Rows::THIRTY_TWO, a, s, g),
            (Self::Combine, 64) => |a, s, g| Kind::Combine.row_check(Rows::SIXTY_FOUR, a, s, g),
            (Self::Mix, 2) => |a, s, g| Kind::Mix.row_check(Rows::TWO, a, s, g),
            (Self::Mix, 4) => |a, s, g| Kind::Mix.row_check(Rows::FOUR, a, s, g),
            (Self::Mix, 8) => |a, s, g| Kind::Mix.row_check(Rows::EIGHT, a, s, g),
            (Self::Mix, 16) => |a, s, g| Kind::Mix.row_check(Rows::SIXTEEN, a, s, g),
            (Self::Mix, 32) => |a, s, g| Kind::Mix.row_check(Rows::THIRTY_TWO, a, s, g),
            (Self::Mix, 64) => |a, s, g| Kind::Mix.row_check(Rows::SIXTY_FOUR, a, s, g),
            _ => unreachable!("unadmitted HC row width"),
        };
        KernelSpec {
            validate,
            ..self.spec()
        }
    }
}

/// Bytes spanned by `rows` rows of four injection gains at `pitch` elements.
pub(in crate::engine::qwen4::direct) fn injection_bytes(rows: Rows, pitch: u32) -> u64 {
    2 * (u64::from(rows.get() - 1) * u64::from(pitch) + 4)
}

/// Bytes to reserve behind an activation of `dims` whose rows are `pitch`
/// elements apart. A vector load of a short last row then stays inside the
/// reservation, as it does for one row.
pub(in crate::engine::qwen4::direct) fn reserve([width, height]: [u32; 2], pitch: u32) -> u64 {
    let last = 2 * u64::from(height - 1) * u64::from(pitch);
    (last + bytes([width, 1]).max(256)).next_multiple_of(256)
}

/// The pinned one-row program with its contract for `rows` token rows.
///
/// The injection gains may be the dense `[4, rows]` matrix or use
/// [`INJECTION_PITCH`]. All other activations are dense `[width, rows]`.
pub(in crate::engine::qwen4::direct) fn contract(guid: &str, rows: Rows) -> Option<Program> {
    let kind = Kind::for_guid(guid)?;
    Some(Program {
        file: kind.file(),
        spec: kind.row_spec(rows),
        scalars: kind.scalars(),
        space: kind.row_space(rows),
    })
}

/// One operand of a row program in kernel order.
#[derive(Debug, PartialEq, Eq)]
pub(in crate::engine::qwen4::direct) struct Operand<'a> {
    pub name: &'a str,
    pub dims: [u32; 2],
    pub weight: bool,
    pub output: bool,
}

impl Node {
    /// Accept a hyper-connection node of the `rows` lane graph. Shapes, types
    /// and persistence must match the row contract exactly.
    pub(in crate::engine::qwen4::direct) fn from_rows(
        g: &GraphBuilder,
        n: &NodeIoView<'_>,
        rows: Rows,
    ) -> Result<Option<Self>, String> {
        let Some(kind) = Kind::for_guid(n.guid) else {
            return Ok(None);
        };
        let dims = kind.row_dims(rows);
        if n.inputs.len() != kind.inputs() || n.outputs.len() + n.inputs.len() != dims.len() {
            return Err(format!("unexpected HC arity at {}", n.name));
        }
        let mut fields = Vec::new();
        for (i, (t, dim)) in n.inputs.iter().chain(&n.outputs).zip(dims).enumerate() {
            if t.dims != dim.map(u64::from)
                || t.bytes != bytes(dim)
                || g.tensor_dtype(TensorId(t.id)) != SynDataType::Bf16
                || t.persistent != (kind.weight() == Some(i))
            {
                return Err(format!("unexpected HC operand {}", t.name));
            }
            fields.push(t.name.to_owned());
        }
        Ok(Some(Self { kind, fields }))
    }

    /// The row program of this node and its operands in kernel order.
    pub(in crate::engine::qwen4::direct) fn rows(&self, rows: Rows) -> (Program, Vec<Operand<'_>>) {
        let kind = self.kind;
        let program = Program {
            file: kind.file(),
            spec: kind.row_spec(rows),
            scalars: kind.scalars(),
            space: kind.row_space(rows),
        };
        let dims = kind.row_dims(rows);
        let operands = self.fields.iter().zip(dims).enumerate();
        let operands = operands
            .map(|(i, (name, dims))| Operand {
                name,
                dims,
                weight: kind.weight() == Some(i),
                output: i >= kind.inputs(),
            })
            .collect();
        (program, operands)
    }
}

/// The complete hyper-connection inventory of one decode step.
pub(in crate::engine::qwen4::direct) fn inventory(nodes: &[Node]) -> Result<(), String> {
    if super::KINDS.map(|k| nodes.iter().filter(|n| n.kind == k).count()) != [4, 80, 81] {
        return Err("incomplete hyper-connection inventory".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests;

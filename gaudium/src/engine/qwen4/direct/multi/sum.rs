//! A product in two halves of its inputs: the halves as matrices of their own
//! (`direct_columns_halves_gaudi2.c`), and the sum of the two FP32 products, rounded to BF16 once
//! (`direct_f32_sum_gaudi2.c`).
use super::*;
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{Bf16, F32},
        IndexSpace, KernelSpec,
        Operand::{self, Input, Output},
    },
};

const FILE: &str = "direct_f32_sum_gaudi2.o";
const TEXT: [u8; 48] = abi::pin("e8355bfa7fc7a27446098693fdeba6a7d143f48a3154c5664ebd89d0913b95f32d3406e196c7f0bd70130452b7d947d1");
const OPS: &[Operand] = &[Input(F32), Output(Bf16)];
const HALVES: &str = "direct_columns_halves_gaudi2.o";
const HALVES_TEXT: [u8; 48] = abi::pin("a1bfaa71d5c65d6dad63f2f3a8171eeec10606fd3f3a3cb6184a7558902f69e3f2495001b7694a8f0be3cc6e5cb56926");
const HALVES_OPS: &[Operand] = &[Input(Bf16), Output(Bf16)];
/// The columns of a half: whole rounds of 512, the kernel's loop.
const HALF: &[u32] = &[2048];
/// Values of one point.
const POINT: u32 = 128;
/// The cores one launch has; each takes one box.
const CORES: u32 = 24;

pub(super) fn is_kernel(name: &str) -> bool {
    [FILE, HALVES].contains(&name)
}

// TODO(rusty-bends-overhaul): the boxes cover every point once, one box at most for each core.
fn boxes(points: u32) -> IndexSpace {
    IndexSpace { base: [0; 5], grid: [points, 1, 1, 1, 1], box_size: [points.div_ceil(CORES), 1, 1, 1, 1], first_tpc: 0 }
}

fn space(values: u32) -> Option<IndexSpace> {
    (values > 0 && values.is_multiple_of(POINT)).then(|| boxes(values / POINT))
}

// TODO(rusty-bends-overhaul): every value of the input is once in the output, in its half.
fn halves_fit(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([x, _], &[half]) = (a, s) else { return Err(PacketError::Job) };
    let rows = x.size[1];
    if s != HALF || rows == 0 || boxes(rows) != *g {
        return Err(PacketError::Job);
    }
    abi::check_views(a, HALVES_OPS, &[&[2 * half, rows], &[half, rows, 2]])
}

/// The columns of the `rows` rows of `x` in two matrices, one behind the other at `y`.
pub(super) fn split(x: Span, y: Span, rows: u32) -> Result<(Program, Vec<Tensor>)> {
    let half = HALF[0];
    if rows == 0 || x.bytes() != 4 * u64::from(half) * u64::from(rows) || y.bytes() != x.bytes() {
        return Err("a matrix of another width than its two halves".into());
    }
    let program = Program {
        file: HALVES,
        spec: KernelSpec { text_sha384: HALVES_TEXT, operands: HALVES_OPS, scalar_words: 1, validate: halves_fit },
        scalars: HALF,
        space: boxes(rows),
    };
    Ok((program, vec![Tensor::dense(x, &[2 * half, rows])?, Tensor::dense(y, &[half, rows, 2])?]))
}

// TODO(rusty-bends-overhaul): every value of the output is the sum of its two parts.
fn fits(a: &[Tensor], s: &[u32], g: &IndexSpace) -> std::result::Result<(), PacketError> {
    let ([_, y], [2]) = (a, s) else { return Err(PacketError::Job) };
    let values = y.size[0];
    if space(values) != Some(*g) {
        return Err(PacketError::Job);
    }
    abi::check_views(a, OPS, &[&[values, 2], &[values]])
}

/// `parts`: the first products of all values, then the second.
pub(super) fn of_two(parts: Span, y: Span) -> Result<(Program, Vec<Tensor>)> {
    let values = u32::try_from(y.bytes() / 2)?;
    let program = Program {
        file: FILE,
        spec: KernelSpec { text_sha384: TEXT, operands: OPS, scalar_words: 1, validate: fits },
        scalars: &[2],
        space: space(values).ok_or("a sum of a broken number of values")?,
    };
    Ok((program, vec![Tensor::dense(parts, &[values, 2])?, Tensor::dense(y, &[values])?]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_sum_has_one_box_at_most_for_each_core() {
        for rows in [128, 256, 512] {
            let g = space(rows * 2048).unwrap();
            assert_eq!(g.grid[0] * POINT, rows * 2048);
            assert!(g.grid[0].div_ceil(g.box_size[0]) <= CORES);
        }
        assert_eq!((space(0), space(130)), (None, None));
    }
}

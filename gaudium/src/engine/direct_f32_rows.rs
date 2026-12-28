//! The greedy tokens of FP32 readout rows, and the rows in BF16, without reading the rows.
//!
//! A readout with FP32 scores can be taken in blocks of columns, one matrix a block with all rows. The kernel
//! writes each row in token order, rounded once to BF16 as the host's sampler takes it
//! ([`super::direct_row_list`] then lists it), and of each block and lane the largest FP32 score with its
//! place. [`tokens`] reduces those to the first token of each row's largest score.
use crate::engine::direct_abi::{dense, pin, split, CORES};
use g2cf_exec::{
    packets::PacketError,
    tpc::{
        Element::{Bf16, F32, I32},
        IndexSpace, KernelSpec,
        Operand::{self, Input, Output},
        Tensor,
    },
};

pub(crate) const FILE: &str = "direct_f32_rows_gaudi2.o";
pub(crate) const PIN: [u8; 48] = pin("8f354497be548674f6d6df005e39f06c842eeb1726847dd7ddcc4cb675fcff8e7a0a1ecfc9d9f2e6dc67fcb8a39ac767");
pub(crate) const OPS: &[Operand] = &[Input(F32), Output(Bf16), Output(I32)];
const LANES: usize = 64;
/// The largest scores, their vectors, and the largest exponents.
const PLANES: usize = 3;
/// Bytes the kernel leaves of one block of one row.
const BLOCK_BYTES: u64 = (4 * LANES * PLANES) as u64;

/// A readout of `rows` rows whose scores lie in `blocks` blocks of `width` columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Readout {
    pub width: u32,
    pub rows: u32,
    pub blocks: u32,
}

impl Readout {
    /// None: the kernel does not take rows of `scores` scores in blocks of `width`.
    // TODO(rusty-bends-overhaul): the blocks hold every score of the row once and nothing else.
    pub(crate) fn of(scores: u32, width: u32, rows: u32) -> Option<Self> {
        let whole = width > 0 && width.is_multiple_of(128) && scores > 0 && scores.is_multiple_of(width) && rows > 0;
        whole.then(|| Self { width, rows, blocks: scores / width })
    }

    /// The shapes of the scores, the BF16 rows and the largest scores.
    pub(crate) fn shapes(self) -> [Vec<u32>; 3] {
        let Self { width, rows, blocks } = self;
        [vec![width, rows, blocks], vec![width * blocks, rows], vec![LANES as u32, PLANES as u32, blocks, rows]]
    }

    pub(crate) fn best_bytes(self) -> u64 {
        BLOCK_BYTES * u64::from(self.blocks) * u64::from(self.rows)
    }

    pub(crate) fn scalars(self) -> [u32; 1] {
        [self.width / 128]
    }

    /// The blocks of a row are spread over the cores that its share of them allows.
    // TODO(rusty-bends-overhaul): the boxes cover every block of every row once, at most one box a core.
    pub(crate) fn space(self) -> IndexSpace {
        let per_row = (CORES / self.rows).max(1);
        split([self.blocks, self.rows], [self.blocks.div_ceil(per_row), self.rows.div_ceil(CORES)])
    }
}

pub(crate) const SPEC: KernelSpec<'static> =
    KernelSpec { text_sha384: PIN, operands: OPS, scalar_words: 1, validate: checked };

// TODO(rusty-bends-overhaul): a launch reads whole blocks of one readout and writes its rows and their largest scores to ranges of their own.
fn checked(args: &[Tensor], scalars: &[u32], given: &IndexSpace) -> Result<(), PacketError> {
    let [scores, rows, best] = args else { return Err(PacketError::Job) };
    let of = Readout { width: scores.size[0], rows: scores.size[1], blocks: scores.size[2] };
    let known = Readout::of(of.width.checked_mul(of.blocks).ok_or(PacketError::Job)?, of.width, of.rows);
    let apart = !scores.buffer.overlaps(rows.buffer) && !scores.buffer.overlaps(best.buffer) && !rows.buffer.overlaps(best.buffer);
    if known != Some(of) || *scalars != of.scalars() || *given != of.space() || !apart {
        return Err(PacketError::Job);
    }
    let [a, b, c] = of.shapes();
    dense(scores, &a, 4)?;
    dense(rows, &b, 2)?;
    dense(best, &c, 4)
}

/// The first token of the largest score of each row, from what the kernel left of `of`.
// TODO(rusty-bends-overhaul): the token is the first of the row's largest FP32 score, and a row with a score that is no finite number gives an error.
pub(crate) fn tokens(of: Readout, best: &[u8]) -> Result<Vec<i32>, String> {
    if best.len() as u64 != of.best_bytes() {
        return Err(format!("{} bytes of largest scores for {of:?}", best.len()));
    }
    let word = |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let row_bytes = best.len() / of.rows as usize;
    best.chunks_exact(row_bytes)
        .map(|row| {
            let mut top: Option<(f32, usize)> = None;
            for (b, block) in row.chunks_exact(BLOCK_BYTES as usize).enumerate() {
                let (scores, rest) = block.split_at(4 * LANES);
                let (places, exponents) = rest.split_at(4 * LANES);
                for lane in 0..LANES {
                    let at = |plane: &[u8]| word(&plane[4 * lane..]);
                    if at(exponents) == 0x7F80_0000 {
                        return Err("nonfinite logit row".to_owned());
                    }
                    let score = f32::from_bits(at(scores) as u32);
                    let column = usize::try_from(at(places)).unwrap_or(usize::MAX).saturating_mul(LANES).saturating_add(lane);
                    if column >= of.width as usize {
                        return Err(format!("the largest score of a lane at column {column} of {}", of.width));
                    }
                    let token = b * of.width as usize + column;
                    if top.is_none_or(|(s, t)| score > s || score == s && token < t) {
                        top = Some((score, token));
                    }
                }
            }
            top.map(|(_, token)| token as i32).ok_or_else(|| "a row without scores".to_owned())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the kernel leaves of `rows` (each `blocks * width` scores).
    fn left(of: Readout, rows: &[Vec<f32>]) -> Vec<u8> {
        let mut out = Vec::new();
        for block in rows.iter().flat_map(|r| r.chunks_exact(of.width as usize)) {
            let mut planes = [[0i32; LANES]; PLANES];
            for lane in 0..LANES {
                let mut top = f32::NEG_INFINITY;
                for (v, &x) in block.iter().skip(lane).step_by(LANES).enumerate() {
                    planes[2][lane] = planes[2][lane].max((x.to_bits() & 0x7F80_0000) as i32);
                    if x > top {
                        (top, planes[1][lane]) = (x, v as i32);
                    }
                }
                planes[0][lane] = top.to_bits() as i32;
            }
            out.extend(planes.iter().flatten().flat_map(|w| w.to_le_bytes()));
        }
        out
    }

    #[test]
    fn the_first_of_equal_largest_scores_wins_across_lanes_and_blocks() {
        let of = Readout::of(768, 256, 4).unwrap();
        let mut rows = vec![vec![-3.0f32; 768]; 4];
        for at in [700, 300, 299, 363] {
            rows[0][at] = 5.0;
        }
        rows[1][767] = -2.5;
        // both zeros are one score
        rows[2][400] = 0.0;
        rows[2][130] = -0.0;
        assert_eq!(tokens(of, &left(of, &rows)).unwrap(), [299, 767, 130, 0]);
        rows[3][511] = f32::NAN;
        assert!(tokens(of, &left(of, &rows)).is_err());
        rows[3][511] = f32::INFINITY;
        assert!(tokens(of, &left(of, &rows)).is_err());
    }

    #[test]
    fn only_whole_blocks_are_taken_and_damaged_places_are_refused() {
        assert_eq!(Readout::of(131_072, 4_096, 3).unwrap().blocks, 32);
        assert!(Readout::of(131_072 + 128, 4_096, 1).is_none());
        assert!(Readout::of(192, 64, 1).is_none());
        for rows in 1..=64 {
            Readout::of(131_072, 4_096, rows).unwrap().space();
        }
        let of = Readout::of(256, 256, 1).unwrap();
        let mut bytes = left(of, &[vec![1.0; 256]]);
        assert!(tokens(of, &bytes[4..]).is_err());
        bytes[4 * LANES..4 * LANES + 4].copy_from_slice(&4i32.to_le_bytes());
        assert!(tokens(of, &bytes).is_err());
    }
}

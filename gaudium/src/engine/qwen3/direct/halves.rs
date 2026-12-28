//! Where the state of the recurrent layers lies between two prompt tiles.
//!
//! A layer has the state in front of an even chunk of 64 positions and the one in front of an odd
//! one side by side (`L{l}_gs`), and a step of up to 64 rows takes each from its place. A wide tile
//! starts at an even chunk, but its program reads the half its parity names and writes the other, as
//! it does with the convolution's rows. Between two tiles the state is moved where the next one
//! looks for it.
use super::{layout::Layout, Result};
use crate::engine::shared::lease::Lease;
use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag},
    tpc::Element,
};

/// The state in front of an even chunk, in the half of the odd ones or its own.
pub(super) struct Halves {
    /// The copies of every layer from the first half to the second, and back.
    moves: [PreparedDag; 2],
    /// The state of the next even chunk is in the second half.
    second: bool,
}

/// The two halves of each recurrent layer's states.
// TODO(rusty-bends-overhaul): the halves are disjoint, equal and all of a layer's field.
fn halves(l: &Layout, slab: Span) -> Result<Vec<[Span; 2]>> {
    l.geom
        .recurrent()
        .map(|layer| {
            let f = l.fields.get(&format!("L{layer}_gs")).ok_or("missing recurrent state")?;
            if f.offset < l.weight_bytes || f.offset + f.bytes > l.state_end || !f.bytes.is_multiple_of(256) {
                return Err("recurrent state outside the state".into());
            }
            let half = f.bytes / 2;
            Ok([slab.subspan(f.offset, half)?, slab.subspan(f.offset + half, half)?])
        })
        .collect()
}

impl Halves {
    /// `None` for a model without recurrent layers.
    pub(super) fn build(s: &mut DagSession, l: &Layout, slab: Span) -> Result<Option<Self>> {
        if !l.geom.recurs() {
            return Ok(None);
        }
        let layers = halves(l, slab)?;
        let mut copies = |from: usize| -> Result<PreparedDag> {
            let nodes = layers
                .iter()
                .map(|h| {
                    let copy = EdmaTransfer::linear(h[from], h[1 - from], h[from].bytes().try_into()?, Element::F32)?;
                    Ok(Node { op: Operation::Edma(copy), after: vec![] })
                })
                .collect::<Result<Vec<_>>>()?;
            let program = s.prepare(|_| Ok(nodes))?;
            s.verify_program(&program)?;
            Ok(program)
        };
        Ok(Some(Self { moves: [copies(0)?, copies(1)?], second: false }))
    }

    /// The state was cleared or restored: every chunk's is in its own half.
    pub(super) fn reset(&mut self) {
        self.second = false;
    }

    /// Another card's state lies, or will, in the `second` half, or in the first.
    // TODO(rusty-bends-overhaul): it is behind the rows before the next tile, in the half that tile reads.
    pub(super) fn arrived(&mut self, second: bool) {
        self.second = second;
    }

    /// Whether the state of the next even chunk lies in the second half.
    #[cfg(feature = "rapid-family")]
    pub(super) fn second(&self) -> bool {
        self.second
    }

    /// Moves the state to the `second` half, or to the first.
    pub(super) fn settle(&mut self, s: &mut DagSession, lease: &Lease, second: bool) -> Result<()> {
        if self.second != second {
            lease.before_program()?;
            s.run(&self.moves[usize::from(self.second)])?;
            self.second = second;
        }
        Ok(())
    }

    /// A wide tile ran from the half `odd` names and left its state in the other. `rows` of its rows
    /// were the prompt's: the state belongs to the chunk they end in, and goes to its half when that is
    /// an odd one, whose rows follow in steps of up to 64.
    // TODO(rusty-bends-overhaul): after an odd chunk's state nothing but such steps, or a move of it
    // with its rows, comes before the next even chunk.
    pub(super) fn crossed(&mut self, s: &mut DagSession, lease: &Lease, odd: bool, rows: usize) -> Result<()> {
        self.second = !odd;
        if !(rows / CHUNK).is_multiple_of(2) {
            self.settle(s, lease, true)?;
            self.reset();
        }
        Ok(())
    }

    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        self.moves.iter().try_for_each(|p| Ok(s.verify_program(p)?))
    }
}

/// Rows of the narrowest tile whose recurrence takes whole chunks, and of a chunk.
const WIDE: usize = crate::engine::direct_gdn::WIDE as usize;
const CHUNK: usize = crate::engine::direct_gdn::CHUNK as usize;

/// The width of the next tile of a prompt with `remaining` rows from `pos` on, and how many of its
/// rows are the prompt's, for a model with recurrent layers and no 512-row tile here.
// TODO(rusty-bends-overhaul): a tile of 128 rows and more starts at an even chunk, a narrower one
// ends at one or at the prompt's end, and only the last tile of a prompt is padded otherwise.
pub(super) fn tile(pos: usize, remaining: usize) -> (usize, usize) {
    let into = pos % WIDE;
    if into > 0 {
        return (CHUNK, remaining.min(WIDE - into).min(CHUNK));
    }
    let w = super::runtime::prompt_width(remaining);
    (w, remaining.min(w))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tiles_of_a_prompt_cover_it_once_and_wide_ones_start_at_an_even_chunk() {
        for start in [0, 1, 37, 64, 100, 127, 128, 511] {
            for rows in 1..=1100 {
                let (mut pos, end, mut padded) = (start, start + rows, 0);
                while pos < end {
                    let (w, n) = tile(pos, end - pos);
                    assert!(matches!(w, 64 | 128 | 256) && (1..=w).contains(&n) && pos + n <= end);
                    assert!(w == 64 || pos.is_multiple_of(128) && (n == w || pos + n == end), "{w} at {pos}");
                    padded += usize::from(n < w);
                    pos += n;
                }
                // (one behind an unaligned start and one at the end)
                assert!(pos == end && padded <= 3, "{start} {rows}: {padded}");
            }
        }
    }
}

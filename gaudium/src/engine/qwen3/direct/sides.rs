//! Both sides of the convolution rows of the recurrent layers.
//!
//! A step of a reply reads the rows one side kept and writes its own to the other, and the next step
//! goes back. A whole step takes both sides as one operand and [`KEPT_ROW`], a word that names the row
//! it goes on behind, so one program serves both directions. Every other program names its sides.
use super::{layout::Layout, Result};
use g2cf_exec::arena::{Span, CACHE_LINE};

/// The row a whole step goes on behind, counted over both sides.
pub(super) const KEPT_ROW: &str = "#cs_row";

/// Bytes of the three inputs one row keeps for the convolution behind it.
fn row_bytes(l: &Layout) -> u64 {
    l.geom.recurrent_widths()[0] * 3 * 4
}

/// Where both sides of layer `layer` start in the arena, and the rows of a side.
// TODO(rusty-bends-overhaul): the two sides are equal, hold whole rows and lie directly behind each
// other in the state of the layout.
pub(super) fn of(l: &Layout, layer: usize) -> Result<(u64, u32)> {
    let side = |i: usize| l.fields.get(&format!("#L{layer}.cs.{i}")).ok_or_else(|| format!("layer {layer} has no side {i}"));
    let (a, b, row) = (side(0)?, side(1)?, row_bytes(l));
    if row == 0 || a.bytes != b.bytes || !a.bytes.is_multiple_of(row) || a.offset + a.bytes != b.offset || a.offset < l.weight_bytes || b.offset + b.bytes > l.state_end {
        return Err(format!("the sides of layer {layer} are not one operand").into());
    }
    Ok((a.offset, u32::try_from(a.bytes / row)?))
}

/// Both sides of layer `layer` in `slab`, and the rows of a side.
pub(super) fn span(l: &Layout, slab: Span, layer: usize) -> Result<(Span, u32)> {
    let (at, rows) = of(l, layer)?;
    Ok((slab.subspan(at, 2 * u64::from(rows) * row_bytes(l))?, rows))
}

/// The sides of every recurrent layer, for the check in front of each launch.
pub(super) struct Sides {
    layers: Vec<u64>,
    row: u64,
    rows: u32,
}

impl Sides {
    /// `None` for a load without the word.
    pub(super) fn new(l: &Layout) -> Result<Option<Self>> {
        if !l.fields.contains_key(KEPT_ROW) {
            return Ok(None);
        }
        let all = l.geom.recurrent().map(|i| of(l, i)).collect::<Result<Vec<_>>>()?;
        let rows = all.first().ok_or("a kept row without a recurrent layer")?.1;
        if all.iter().any(|x| x.1 != rows) {
            return Err("recurrent layers keep different numbers of rows".into());
        }
        Ok(Some(Self { layers: all.into_iter().map(|x| x.0).collect(), row: row_bytes(l), rows }))
    }

    /// The word of a step of `t` rows that reads side `odd` behind its row `previous`.
    pub(super) fn word(&self, t: u32, odd: bool, previous: u32) -> Result<u32> {
        if previous >= self.rows {
            return Err(format!("kept row {previous} of {}", self.rows).into());
        }
        let word = u32::from(odd) * self.rows + previous;
        self.check(word, t)?;
        Ok(word)
    }

    /// Whether a step of `t` rows may run with `word`: the kernel computes both addresses from it.
    // TODO(rusty-bends-overhaul): in every layer the row read and the `t` rows written are aligned, lie
    // within the layer's two sides and never on the same side.
    fn check(&self, word: u32, t: u32) -> Result<()> {
        let (word, t, rows) = (u64::from(word), u64::from(t), u64::from(self.rows));
        // (as the kernel has it)
        let other = if word < rows { rows } else { 0 };
        for &at in &self.layers {
            let end = at + 2 * rows * self.row;
            let (read, write) = (at + word * self.row, at + other * self.row);
            let aligned = [read, write].iter().all(|a| a.is_multiple_of(CACHE_LINE));
            let inside = read + self.row <= end && write + t * self.row <= end;
            let apart = read + self.row <= write || write + t * self.row <= read;
            if t == 0 || t > rows || !(aligned && inside && apart) {
                return Err(format!("a step of {t} rows cannot go on behind kept row {word} of twice {rows}").into());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: u64 = 8192 * 3 * 4;

    fn sides(rows: u32) -> Sides {
        Sides { layers: vec![4096, 4096 + 2 * u64::from(rows) * ROW], row: ROW, rows }
    }

    #[test]
    fn a_step_reads_one_side_and_writes_the_other() {
        for rows in [1, 8, 16] {
            let s = sides(rows);
            for t in [1, 8, 16].into_iter().filter(|t| *t <= rows) {
                for previous in 0..rows {
                    assert_eq!(s.word(t, false, previous).unwrap(), previous);
                    assert_eq!(s.word(t, true, previous).unwrap(), rows + previous);
                }
            }
        }
    }

    #[test]
    fn a_wrong_kept_row_never_reaches_the_card() {
        for rows in [1, 8, 16] {
            let s = sides(rows);
            for odd in [false, true] {
                // (behind the end of its side: the first row of the other one, or past both)
                assert!(s.word(1, odd, rows).is_err() && s.word(1, odd, u32::MAX).is_err());
            }
            assert!(s.check(2 * rows - 1, rows).is_ok());
            for word in [2 * rows, 2 * rows + 1, u32::MAX] {
                assert!(s.check(word, 1).is_err(), "{word} of twice {rows}");
            }
            // more rows than a side has, or none
            assert!(s.check(0, rows + 1).is_err() && s.check(0, 0).is_err());
            // an address the vector unit would round down
            let bent = Sides { layers: vec![4096, 4096 + 2 * u64::from(rows) * ROW + 64], ..s };
            assert!(bent.word(1, false, 0).is_err());
            let odd_rows = Sides { layers: vec![4096], row: ROW + 4, rows };
            assert!(odd_rows.word(1, true, 0).is_err());
        }
    }
}

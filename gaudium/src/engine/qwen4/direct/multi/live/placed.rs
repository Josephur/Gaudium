//! What a step reads for the rows of a picture, and where the rotary rows of its slots lie.
//!
//! The programs of a step know no pictures. A row of a picture has the ID of a row the host writes
//! behind the token table ([`RowsBindings::table`]), and the second word of a cursor says how far
//! the rotary row of a slot lies from the slot: 0 for text, the shift of the positions for text
//! behind a picture, and for a tile whose slots have no one shift the way to rows of its own behind
//! the rotary tables. So a picture is read in the same tiles as text, on every lane.
//!
//! The host waits for each step, so the rows behind the tables belong to one step at a time,
//! whichever lanes it holds.
use super::super::super::planner::{PLACED_ROWS, PLACED_SLOTS, ROPE_ROW, TOKEN_ROW};
use super::*;
use crate::engine::shared::image_rows::Images;
use crate::vision::mrope::mrope_rows;
use std::borrow::Cow;

/// The pictures of a request in their places, and the turns of their positions.
#[derive(Clone)]
pub(super) struct Pictures {
    images: Images,
    theta: f64,
    dim: usize,
    sections: [u64; 3],
}

impl Pictures {
    // TODO(rusty-bends-overhaul): a row of a picture is as long as one of the token table.
    pub(super) fn new(model: &ModelSpec, sections: [u64; 3], images: Images) -> Result<Self> {
        if images.row_bytes() as u64 != TOKEN_ROW || images.deep() != 0 {
            return Err("pictures of another model".into());
        }
        Ok(Self { images, theta: model.rope_theta, dim: model.rotary_dim as usize, sections })
    }

    /// How far the position of `slot` lies from it, where all three sections have the same.
    fn shift(&self, slot: usize) -> Option<i64> {
        let [t, h, w] = [0, 1, 2].map(|section| self.images.layout.position(slot, section));
        (t == h && h == w).then(|| t - slot as i64)
    }
}

/// The rows behind the tables that one step reads.
#[derive(Default)]
pub(super) struct Placed {
    tokens: Vec<u8>,
    rope: [Vec<u8>; 2],
}

impl Placed {
    /// The IDs and the second word of the cursor of the tile that reads `input` from `pos`, whose
    /// rotary tables have `ctx` rows of their own.
    // TODO(rusty-bends-overhaul): every row takes the embedding of its slot, and every slot from the
    // first of the block of four `pos` lies in to the tile's last takes the row of its positions: one
    // of the table, or one written here. Tiles of one step share no written row.
    pub(super) fn tile<'a>(&mut self, pictures: Option<&Pictures>, ctx: u64, pos: usize, input: &'a [i32]) -> Result<(Cow<'a, [i32]>, i64)> {
        let Some(p) = pictures else { return Ok((input.into(), 0)) };
        // (the last row of a block turns the key of the block's first)
        let slots = pos / 4 * 4..pos + input.len();
        let shift = p.shift(slots.start).filter(|&d| slots.clone().all(|slot| p.shift(slot) == Some(d)));
        let way = match shift {
            Some(way) => way,
            None => {
                let at = self.rope[0].len() as u64 / ROPE_ROW;
                let (cos, sin) = mrope_rows(p.theta, p.dim, p.sections, slots.start, slots.end, |slot, section| p.images.layout.position(slot, section))?;
                self.rope[0].extend(cos);
                self.rope[1].extend(sin);
                (ctx + at) as i64 - slots.start as i64
            }
        };
        let mut ids = Cow::Borrowed(input);
        for r in p.images.overlap(pos.try_into()?, input.len().try_into()?, ctx)? {
            let first = i32::try_from(VOCAB + self.tokens.len() / TOKEN_ROW as usize)?;
            (first..).zip(&mut ids.to_mut()[r.at..r.at + r.rows.len()]).for_each(|(row, id)| *id = row);
            self.tokens.extend_from_slice(&p.images.part(&r, 0)?);
        }
        let used = [self.rope[0].len() as u64 / ROPE_ROW, self.tokens.len() as u64 / TOKEN_ROW];
        if used[0] > PLACED_SLOTS || used[1] > PLACED_ROWS || slots.start as i64 + way < 0 {
            return Err("more rows of pictures than a step has room for".into());
        }
        Ok((ids, way))
    }

    /// Puts the rows behind the tables of `b`, before the step that reads them. One place serves every
    /// tile and every lane.
    // TODO(rusty-bends-overhaul): no launch that reads these rows is in flight while they are written, and
    // nothing writes them again before the step they are for is done.
    pub(super) fn write(&self, s: &mut DagSession, buf: Buffers, b: &RowsBindings<'_>, ctx: u64) -> Result<()> {
        let tables = [("embed_table", VOCAB as u64 * TOKEN_ROW, &self.tokens), ("rope_c", ctx * ROPE_ROW, &self.rope[0]), ("rope_s", ctx * ROPE_ROW, &self.rope[1])];
        for (name, own, rows) in tables {
            if !rows.is_empty() {
                buf.put(s, b.table(name)?.subspan(own, rows.len() as u64)?, rows)?;
            }
        }
        Ok(())
    }
}

/// Both words of a cursor: the slot of the first row, and the way from a slot to its rotary row.
// TODO(rusty-bends-overhaul): every cursor of a step is written whole, so no step takes the way of
// the one before it.
pub(in super::super) fn cursor(pos: usize, way: i64) -> Result<[u8; 8]> {
    let mut words = [0; 8];
    words[..4].copy_from_slice(&control(pos)?);
    words[4..].copy_from_slice(&i32::try_from(way)?.to_le_bytes());
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::{ImageSpan, PromptLayout};

    const CTX: u64 = 4096;

    /// Text, a picture of 3 x 4 rows from slot `start`, and text.
    fn prompt(start: usize, len: usize) -> Pictures {
        let model = crate::engine::qwen4::tests::spec_35b();
        let mut pos3 = Vec::new();
        for slot in 0..len {
            pos3.push(match slot {
                s if s < start => [s as i32; 3],
                s if s < start + 12 => {
                    let i = (s - start) as i32;
                    [start as i32, start as i32 + i / 4, start as i32 + i % 4]
                }
                s => [s as i32 - 8; 3],
            });
        }
        let spans = vec![ImageSpan { start, len: 12, rows: 3, cols: 4, emb_row: 0 }];
        let mut images = Images::placed(PromptLayout { pos3, spans, delta: -8 }, [1, 2048]);
        images.fill(0, &std::sync::Arc::new((0..12u16).flat_map(|i| [0x3f80 + i; 2048]).collect())).unwrap();
        Pictures::new(&model, [11, 11, 10], images).unwrap()
    }

    /// The rotary row `at` of the tables with `placed` behind them.
    fn rope(p: &Pictures, placed: &Placed, at: i64) -> [Vec<u8>; 2] {
        if at < CTX as i64 {
            let (c, s) = mrope_rows(p.theta, p.dim, p.sections, at as usize, at as usize + 1, |slot, _| slot as i64).unwrap();
            return [c, s];
        }
        let from = (at - CTX as i64) as usize * ROPE_ROW as usize;
        [0, 1].map(|i| placed.rope[i][from..from + ROPE_ROW as usize].to_vec())
    }

    #[test]
    fn every_slot_of_a_tile_takes_its_own_position_and_embedding() {
        for start in [0, 5, 60, 64, 66] {
            let p = prompt(start, 200);
            for rows in [1, 8, 32, 64, 128] {
                let mut placed = Placed::default();
                let mut extra = 0;
                for pos in (0..200 - 128).step_by(rows) {
                    let input: Vec<i32> = (0..rows).map(|i| 1000 + (pos + i) as i32).collect();
                    let (ids, way) = placed.tile(Some(&p), CTX, pos, &input).unwrap();
                    for (slot, (&id, &own)) in (pos..).zip(ids.iter().zip(&input)) {
                        match p.images.layout.span_at(slot) {
                            None => assert_eq!(id, own),
                            Some(_) => {
                                let at = (id as usize - VOCAB) * TOKEN_ROW as usize;
                                assert_eq!(placed.tokens[at..at + 2], (0x3f80 + (slot - start) as u16).to_le_bytes());
                            }
                        }
                    }
                    // (the keys of a block turn by the row of its first slot, up to three before the tile)
                    for slot in pos / 4 * 4..pos + rows {
                        let (c, s) = mrope_rows(p.theta, p.dim, p.sections, slot, slot + 1, |slot, section| p.images.layout.position(slot, section)).unwrap();
                        assert_eq!(rope(&p, &placed, slot as i64 + way), [c, s], "start {start} rows {rows} slot {slot}");
                    }
                    // text on one side of the picture needs no row of its own
                    let own = placed.rope[0].len();
                    assert!(own == extra || pos / 4 * 4 < start + 12 && start < pos + rows, "start {start} rows {rows} pos {pos}");
                    extra = own;
                }
            }
        }
    }

    #[test]
    fn text_takes_the_table_and_too_many_rows_are_refused() {
        let mut placed = Placed::default();
        assert_eq!(placed.tile(None, CTX, 7, &[1, 2]).unwrap(), (vec![1, 2].into(), 0));
        let p = prompt(64, 300);
        assert_eq!(placed.tile(Some(&p), CTX, 0, &[1; 64]).unwrap(), (vec![1; 64].into(), 0));
        // behind the picture, and behind the prompt
        assert_eq!(placed.tile(Some(&p), CTX, 128, &[1; 64]).unwrap(), (vec![1; 64].into(), -8));
        assert_eq!(placed.tile(Some(&p), CTX, 4000, &[1]).unwrap(), (vec![1].into(), -8));
        assert!(placed.tokens.is_empty() && placed.rope[0].is_empty());
        for _ in 0..33 {
            placed.tile(Some(&p), CTX, 64, &[1; 64]).unwrap();
        }
        assert!(placed.tile(Some(&p), CTX, 64, &[1; 64]).is_err());
        assert_eq!(cursor(9, -8).unwrap(), [9, 0, 0, 0, 0xf8, 0xff, 0xff, 0xff]);
        assert!(cursor(9, i64::MAX).is_err());
    }

    #[test]
    fn a_tile_of_a_picture_that_has_no_rows_yet_is_refused() {
        let p = prompt(64, 200);
        let model = crate::engine::qwen4::tests::spec_35b();
        let waiting = |width| {
            let of = &p.images.layout;
            Images::placed(PromptLayout { pos3: of.pos3.clone(), spans: of.spans.clone(), delta: of.delta }, [1, width])
        };
        assert!(Pictures::new(&model, [11, 11, 10], waiting(1024)).is_err());
        let late = Pictures::new(&model, [11, 11, 10], waiting(2048)).unwrap();
        assert!(Placed::default().tile(Some(&late), CTX, 64, &[1; 64]).is_err());
        // (the text in front of it does not wait)
        assert!(Placed::default().tile(Some(&late), CTX, 0, &[1; 64]).is_ok());
    }
}

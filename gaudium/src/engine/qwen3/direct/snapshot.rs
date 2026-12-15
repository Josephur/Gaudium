//! A resident prefix is usable only by this model owner. It is a copy
//! from a drained prefill, never from a speculative branch.
use super::{layout::Layout, Result};
use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag},
    tpc::Element,
};

pub(super) const BACKUP: &str = "#prefix";
const HIDDEN: u64 = 5120 * 2;
const PIECE: u64 = 32 << 20;

pub(super) fn size(l: &Layout) -> Result<u64> {
    l.state_end
        .checked_sub(l.weight_bytes)
        .and_then(|n| n.checked_add(HIDDEN))
        .filter(|n| n.is_multiple_of(128) && *n > HIDDEN)
        .ok_or_else(|| "bad Direct prefix extent".into())
}
#[derive(Default)]
struct Saved {
    ids: Vec<u32>,
    odd: bool,
    spine: bool,
}
pub(super) struct Cache {
    backup: PreparedDag,
    restore: PreparedDag,
    saved: Saved,
}
pub(super) struct Resume {
    pub rows: usize,
    pub odd: bool,
    pub common: usize,
}
impl Saved {
    // TODO(rusty-bends-overhaul): a matching prefix restores both banks,
    // including the last valid row. A missing drafter context is a miss.
    fn match_prompt(&self, prompt: &[u32], spine: bool) -> Resume {
        let common = self
            .ids
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let mut pos = common;
        while pos < prompt.len() {
            pos += if prompt.len() - pos <= 128 { 128 } else { 256 };
        }
        if common > 0 && common == self.ids.len() && (!spine || self.spine) && pos <= 4096 {
            Resume {
                rows: common,
                odd: self.odd,
                common,
            }
        } else {
            Resume {
                rows: 0,
                odd: false,
                common,
            }
        }
    }
}
impl Cache {
    // TODO(rusty-bends-overhaul): backup ranges follow the entire state and
    // workspace; the hidden row and all cache banks are disjoint on both sides.
    pub(super) fn build(s: &mut DagSession, l: &Layout, slab: Span) -> Result<Option<Self>> {
        let Some(b) = l.fields.get(BACKUP) else {
            return Ok(None);
        };
        if b.bytes != size(l)? || b.offset < l.state_end {
            return Err("prefix layout mismatch".into());
        }
        let h = l.fields.get("h_final").ok_or("no prompt output")?;
        if h.bytes < HIDDEN
            || h.offset < l.state_end
            || h.offset.checked_add(HIDDEN).is_none_or(|n| n > b.offset)
        {
            return Err("prefix hidden row outside work area".into());
        }
        let n = l.state_end - l.weight_bytes;
        let mut build = |reverse: bool| -> Result<PreparedDag> {
            let mut nodes = vec![];
            let mut add = |a: u64, d: u64, len: u64| -> Result<()> {
                let (from, to) = if reverse { (d, a) } else { (a, d) };
                nodes.push(Node {
                    op: Operation::Edma(EdmaTransfer::linear(
                        slab.subspan(from, len)?,
                        slab.subspan(to, len)?,
                        len.try_into()?,
                        Element::Bf16,
                    )?),
                    after: vec![],
                });
                Ok(())
            };
            let mut start = 0;
            while start < n {
                let part = (n - start).min(PIECE);
                add(l.weight_bytes + start, b.offset + start, part)?;
                start += part;
            }
            add(h.offset, b.offset + n, HIDDEN)?;
            let graph = s.prepare(|_| Ok(nodes))?;
            s.verify_program(&graph)?;
            Ok(graph)
        };
        Ok(Some(Self {
            backup: build(false)?,
            restore: build(true)?,
            saved: Saved::default(),
        }))
    }
    pub(super) fn resume(&self, s: &mut DagSession, ids: &[u32], spine: bool) -> Result<Resume> {
        let r = self.saved.match_prompt(ids, spine);
        if r.rows > 0 {
            s.run(&self.restore)?;
        }
        Ok(r)
    }
    pub(super) fn save(
        &mut self,
        s: &mut DagSession,
        ids: &[u32],
        odd: bool,
        spine: bool,
    ) -> Result<()> {
        self.saved.ids.clear();
        s.run(&self.backup)?;
        self.saved = Saved {
            ids: ids.into(),
            odd,
            spine,
        };
        Ok(())
    }
    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        s.verify_program(&self.backup)?;
        s.verify_program(&self.restore)?;
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_prefix_and_suffix_bounds() {
        let mut x = Saved {
            ids: vec![17; 385],
            odd: true,
            spine: false,
        };
        assert_eq!(x.match_prompt(&[17; 385], true).rows, 0);
        assert_eq!(x.match_prompt(&[17; 385], false).rows, 385);
        assert_eq!(x.match_prompt(&[17; 384], false).rows, 0);
        x.spine = true;
        assert_eq!(x.match_prompt(&[17; 640], true).rows, 385);
        assert_eq!(x.match_prompt(&[17; 4095], false).rows, 0);
        assert_eq!(x.match_prompt(&[17; 900], false).odd, true);
        x.ids[300] = 18;
        let m = x.match_prompt(&[17; 500], false);
        assert_eq!((m.common, m.rows), (300, 0));
    }
}

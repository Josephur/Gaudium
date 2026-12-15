//! A resident prefix is usable only by this model owner. It is a copy
//! from a drained prefill, never from a speculative branch.
use super::{
    layout::{Layout, LAYERS},
    step::stagger,
    Result, KV_CHUNK,
};
use crate::engine::qwen4::direct::device::Lease;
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
// A complete prefix and the last three preceding 512-row boundaries.
// Each boundary needs the final GDN state and just one convolution row.
// The final linear KV already contains every earlier prefix. No speculative
// replay rows from a previous request may be consumed at first decode.
const INTERVAL: usize = 2 * stagger::ROWS;
const GDN_LAYERS: usize = LAYERS - LAYERS / 4;
const DRAFT_LAYERS: usize = 5;
const COPY_LIMIT: usize = 32;
const MARKS: usize = 3;
const RECURRENT: u64 = 48 * 128 * 128 * 4;
const CONV: u64 = 10240 * 3 * 4;
const FRAME: u64 = GDN_LAYERS as u64 * (RECURRENT + CONV);

#[derive(Default)]
struct Saved {
    ids: Vec<u32>,
    odd: bool,
    spine: bool,
    marks: [usize; MARKS],
}
struct Copies {
    backup: Vec<PreparedDag>,
    restore: Vec<PreparedDag>,
}
pub(super) struct Cache {
    finished: [Copies; 2],
    points: Vec<Copies>,
    saved: Saved,
    pending: [usize; MARKS],
}
pub(super) struct Resume {
    pub rows: usize,
    pub odd: bool,
    pub common: usize,
    point: Option<usize>,
}

impl Saved {
    // TODO(rusty-bends-overhaul): clear the old prompt's index before
    // writing any part of its frame. The new index remains private until
    // the final KV and recurrent copies have completed.
    fn claim_frame(&mut self, end: usize, odd: bool) -> Option<usize> {
        if !odd || end == 0 || !end.is_multiple_of(INTERVAL) || end >= KV_CHUNK as usize {
            return None;
        }
        let i = (end / INTERVAL - 1) % MARKS;
        self.marks[i] = 0;
        Some(i)
    }

    // TODO(rusty-bends-overhaul): a checkpoint covers only a verified common
    // prefix with the required context. Earlier points have no logits row
    // so at least one fresh row must follow them.
    fn match_prompt(&self, prompt: &[u32], spine: bool) -> Resume {
        let common = self
            .ids
            .iter()
            .zip(prompt)
            .take_while(|(a, b)| a == b)
            .count();
        let miss = Resume {
            rows: 0,
            odd: false,
            common,
            point: None,
        };
        if common == 0 || (spine && !self.spine) || prompt.len() > KV_CHUNK as usize {
            return miss;
        }
        if common == self.ids.len() {
            let mut pos = common;
            while pos < prompt.len() {
                pos += super::runtime::prompt_width(prompt.len() - pos);
            }
            if pos <= KV_CHUNK as usize {
                return Resume {
                    rows: common,
                    odd: self.odd,
                    common,
                    point: None,
                };
            }
        }
        self.marks
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, n)| *n > 0 && *n <= common && *n < prompt.len())
            .max_by_key(|(_, n)| *n)
            .map(|(i, rows)| Resume {
                rows,
                odd: true,
                common,
                point: Some(i),
            })
            .unwrap_or(miss)
    }
}

struct Mapping {
    history: Vec<(Span, Span)>,
    layers: [Vec<(Span, Span)>; 2],
    marks: Vec<Vec<(Span, Span)>>,
}

// TODO(rusty-bends-overhaul): divide one prefix allocation into disjoint
// frames and linear KV, with no alias to a live activation or cache bank.
fn mapping(l: &Layout, slab: Span) -> Result<Mapping> {
    let b = l.fields.get(BACKUP).ok_or("missing prefix allocation")?;
    if b.bytes != size(l)? || b.offset < l.state_end || slab.bytes() < l.bytes {
        return Err("prefix layout mismatch".into());
    }
    let area = slab.subspan(b.offset, b.bytes)?;
    let mut history = vec![];
    let mut off = FRAME * (1 + MARKS as u64);
    let mut count = 0;
    for (name, f) in &l.fields {
        if !super::layout::kv(name) {
            continue;
        }
        if f.offset < l.weight_bytes
            || f.offset
                .checked_add(f.bytes)
                .is_none_or(|e| e > l.state_end)
            || f.bytes == 0
            || !f.bytes.is_multiple_of(128)
        {
            return Err("prefix KV range".into());
        }
        if name.ends_with("cache") {
            if f.bytes != KV_CHUNK * 1024 * 2 {
                return Err("linear prefix KV required".into());
            }
            count += 1;
        }
        history.push((
            slab.subspan(f.offset, f.bytes)?,
            area.subspan(off, f.bytes)?,
        ));
        off = off.checked_add(f.bytes).ok_or("prefix history overflow")?;
    }
    if count != 2 * (LAYERS / 4 + DRAFT_LAYERS) {
        return Err("incomplete prefix KV".into());
    }
    let h = l.fields.get("h_final").ok_or("no prompt output")?;
    if h.bytes < HIDDEN
        || h.offset < l.state_end
        || h.offset.checked_add(HIDDEN).is_none_or(|n| n > b.offset)
    {
        return Err("prefix hidden row outside work area".into());
    }
    history.push((slab.subspan(h.offset, HIDDEN)?, area.subspan(off, HIDDEN)?));

    let frame = |i: u64, odd: bool| -> Result<Vec<(Span, Span)>> {
        let dst = area.subspan(i * FRAME, FRAME)?;
        let mut pos = 0;
        let mut spans = Vec::with_capacity(2 * GDN_LAYERS);
        let view = l.bind(slab, stagger::ROWS as u32, odd)?;
        for layer in 0..LAYERS {
            if (layer + 1) % 4 == 0 {
                continue;
            }
            for (label, n) in [("S_out", RECURRENT), ("cs_out", CONV)] {
                let a = view.part(&format!("L{layer}_{label}"), n)?;
                if a.address() < slab.address() + l.weight_bytes
                    || a.address() + n > slab.address() + l.state_end
                {
                    return Err("recurrent prefix view outside state".into());
                }
                spans.push((a, dst.subspan(pos, n)?));
                pos += n;
            }
        }
        if pos != FRAME {
            return Err("incomplete prefix frame".into());
        }
        Ok(spans)
    };
    Ok(Mapping {
        layers: [frame(0, false)?, frame(0, true)?],
        history,
        marks: (1..=MARKS)
            .map(|i| frame(i as u64, true))
            .collect::<Result<_>>()?,
    })
}

fn prepare(
    s: &mut DagSession,
    frame: &[(Span, Span)],
    history: &[(Span, Span)],
    finished: bool,
) -> Result<Copies> {
    let mut make = |restore: bool| -> Result<Vec<PreparedDag>> {
        let kv = if restore || finished { history } else { &[] };
        let mut batches = vec![];
        let moves = frame.iter().chain(kv).copied().collect::<Vec<_>>();
        // TODO(rusty-bends-overhaul): no window exceeds the validated reset
        // copy budget. Every batch drains before the next one can execute.
        for block in moves.chunks(COPY_LIMIT) {
            let mut nodes = vec![];
            for &(from, to) in block {
                if from.bytes() != to.bytes() || from.bytes() > PIECE || from.overlaps(to) {
                    return Err("bad prefix transfer".into());
                }
                let (a, b) = if restore { (to, from) } else { (from, to) };
                nodes.push(Node {
                    op: Operation::Edma(EdmaTransfer::linear(
                        a,
                        b,
                        a.bytes().try_into()?,
                        Element::Bf16,
                    )?),
                    after: vec![],
                });
            }
            let graph = s.prepare(|_| Ok(nodes))?;
            s.verify_program(&graph)?;
            batches.push(graph);
        }
        Ok(batches)
    };
    Ok(Copies {
        backup: make(false)?,
        restore: make(true)?,
    })
}

fn copy_batches(s: &mut DagSession, lease: &Lease, programs: &[PreparedDag]) -> Result<()> {
    for pg in programs {
        lease.before_program()?;
        s.run(pg)?;
    }
    Ok(())
}

impl Cache {
    pub(super) fn build(s: &mut DagSession, l: &Layout, slab: Span) -> Result<Option<Self>> {
        if !l.fields.contains_key(BACKUP) {
            return Ok(None);
        }
        let m = mapping(l, slab)?;
        let finished = [
            prepare(s, &m.layers[0], &m.history, true)?,
            prepare(s, &m.layers[1], &m.history, true)?,
        ];
        let points = m
            .marks
            .iter()
            .map(|frame| prepare(s, frame, &m.history, false))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self {
            finished,
            points,
            saved: Saved::default(),
            pending: [0; MARKS],
        }))
    }
    pub(super) fn resume(
        &mut self,
        s: &mut DagSession,
        lease: &Lease,
        ids: &[u32],
        spine: bool,
    ) -> Result<Resume> {
        let r = self.saved.match_prompt(ids, spine);
        if r.rows > 0 {
            let entry = match r.point {
                Some(i) => &self.points[i],
                None => &self.finished[r.odd as usize],
            };
            copy_batches(s, lease, &entry.restore)?;
        }
        self.pending = self.saved.marks.map(|n| if n <= r.rows { n } else { 0 });
        Ok(r)
    }
    pub(super) fn checkpoint(
        &mut self,
        s: &mut DagSession,
        lease: &Lease,
        end: usize,
        odd: bool,
    ) -> Result<()> {
        let Some(i) = self.saved.claim_frame(end, odd) else {
            return Ok(());
        };
        copy_batches(s, lease, &self.points[i].backup)?;
        self.pending[i] = end;
        Ok(())
    }
    pub(super) fn save(
        &mut self,
        s: &mut DagSession,
        lease: &Lease,
        ids: &[u32],
        odd: bool,
        spine: bool,
    ) -> Result<()> {
        self.saved = Saved::default();
        copy_batches(s, lease, &self.finished[odd as usize].backup)?;
        self.saved = Saved {
            ids: ids.into(),
            odd,
            spine,
            marks: self.pending,
        };
        Ok(())
    }
    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        for entry in self.finished.iter().chain(&self.points) {
            for pg in entry.backup.iter().chain(&entry.restore) {
                s.verify_program(pg)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn interrupted_write_never_relabels_the_old_entry() {
        let mut saved = Saved {
            ids: vec![77; 1800],
            spine: true,
            marks: [512, 1024, 1536],
            ..Default::default()
        };
        for end in [0, 511, 513, 4096, usize::MAX] {
            assert_eq!(saved.claim_frame(end, true), None);
        }
        assert_eq!(saved.claim_frame(512, false), None);
        assert_eq!(saved.marks, [512, 1024, 1536]);
        // Simulate cancellation after reclaiming the 1,536-row frame.
        assert_eq!(saved.claim_frame(3072, true), Some(2));
        assert_eq!(saved.match_prompt(&vec![77; 1600], true).rows, 1024);
        assert_eq!(saved.match_prompt(&saved.ids, true).rows, 1800);
        assert_eq!(saved.marks, [512, 1024, 0]);
    }

    #[test]
    fn exact_prefix_and_suffix_bounds() {
        let mut x = Saved {
            ids: vec![17; 385],
            odd: true,
            spine: false,
            marks: [0; MARKS],
        };
        assert_eq!(x.match_prompt(&[17; 385], true).rows, 0);
        assert_eq!(x.match_prompt(&[17; 385], false).rows, 385);
        assert_eq!(x.match_prompt(&[17; 384], false).rows, 0);
        x.spine = true;
        assert_eq!(x.match_prompt(&[17; 640], true).rows, 385);
        assert_eq!(x.match_prompt(&[17; 4095], false).rows, 0);
        assert!(x.match_prompt(&[17; 900], false).odd);
        x.ids[300] = 18;
        let m = x.match_prompt(&[17; 500], false);
        assert_eq!((m.common, m.rows), (300, 0));
    }

    #[test]
    fn partial_hit_requires_an_earlier_usable_exact_prefix() {
        let mut x = Saved {
            ids: vec![3; 2121],
            odd: false,
            spine: true,
            marks: [2048, 1024, 1536],
        };
        for (common, expected) in [
            (0, 0),
            (512, 0),
            (1023, 0),
            (1024, 1024),
            (1030, 1024),
            (1536, 1536),
            (2048, 2048),
            (2119, 2048),
            (2121, 2121),
        ] {
            let mut r = vec![3; 2387];
            r[common] = 4;
            let a = x.match_prompt(&r, true);
            assert_eq!(a.rows, expected);
            assert_eq!(a.common, common);
            assert_eq!(a.odd, expected > 0 && expected != 2121);
        }
        for (n, want) in [
            (1024, 0),
            (1536, 1024),
            (1537, 1536),
            (2048, 1536),
            (2121, 2121),
            (4097, 0),
        ] {
            assert_eq!(x.match_prompt(&vec![3; n], false).rows, want);
        }
        x.spine = false;
        assert_eq!(x.match_prompt(&vec![3; 2100], true).rows, 0);
        assert_eq!(x.match_prompt(&vec![3; 2100], false).rows, 2048);
    }
    #[test]
    fn distinct_prefix_frames_fit_inside_the_existing_backup() -> Result<()> {
        for fp8 in [false, true] {
            let (s, d) = super::super::tests::model(fp8);
            assert_eq!(d.ring, 0);
            let gs = super::super::graphs(&s, &d);
            let mut l = Layout::plan(&gs, true)?;
            let a = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let m = mapping(&l, a)?;
            assert_eq!(m.marks.len(), 3);
            let backup = a.subspan(l.fields[BACKUP].offset, l.fields[BACKUP].bytes)?;
            let mut save = vec![];
            for frame in m.marks.iter().chain(&m.layers) {
                let mut active = vec![];
                for &(src, dst) in frame.iter().chain(&m.history) {
                    assert!(!src.overlaps(backup));
                    assert!(
                        dst.address() >= backup.address()
                            && dst.address() + dst.bytes() <= backup.address() + backup.bytes()
                    );
                    assert_eq!(src.bytes(), dst.bytes());
                    assert!(active.iter().all(|&s| !src.overlaps(s)));
                    active.push(src);
                }
            }
            for (from, z) in m.layers[0]
                .iter()
                .chain(m.marks.iter().flatten())
                .chain(&m.history)
            {
                assert!(save.iter().all(|&s| !z.overlaps(s)));
                save.push(*z);
                assert!(from.bytes() <= PIECE);
            }
            for ((b0, d0), (b1, d1)) in m.layers[0].iter().zip(&m.layers[1]) {
                assert!(!b0.overlaps(*b1));
                assert_eq!(d0, d1);
            }
            l.fields.get_mut("D0_kcache").unwrap().bytes -= 128;
            assert!(mapping(&l, a).is_err());
        }
        Ok(())
    }
}

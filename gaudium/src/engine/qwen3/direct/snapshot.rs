//! A resident prefix is usable only by this model owner. It is a copy
//! from a drained prefill, never from a speculative branch.
use super::{
    layout::{Layout, LAYERS},
    step::stagger,
    Result, KV_CHUNK,
};
use crate::engine::qwen4::direct::device::Lease;
use crate::engine::rope::Positions;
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
        .checked_sub(l.weight_bytes + l.pinned_kv)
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
    long: bool,
    ids: Vec<u32>,
    /// The form of positions the saved rows were written with: K and V rows hold rotated keys,
    /// so a request of the other form shares none of them (`rope::positions_id`).
    positions: Positions,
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
    history: Copies,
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
    // TODO(rusty-bends-overhaul): a long request may only keep its in-place
    // KV index while the entire saved prefix lies below the next write.
    fn retain_before(&mut self, next_write: usize) {
        if self.long && next_write < self.ids.len() {
            *self = Self {
                long: true,
                ..Self::default()
            };
        }
    }

    fn limit(&self) -> usize {
        if self.long {
            super::LONG as usize
        } else {
            KV_CHUNK as usize
        }
    }

    // TODO(rusty-bends-overhaul): clear the old prompt's index before
    // writing any part of its frame. The new index remains private until
    // the final KV and recurrent copies have completed.
    fn claim_frame(&mut self, end: usize, odd: bool) -> Option<usize> {
        if !odd || end == 0 || !end.is_multiple_of(INTERVAL) || end >= self.limit() {
            return None;
        }
        let i = (end / INTERVAL - 1) % MARKS;
        self.marks[i] = 0;
        Some(i)
    }

    // TODO(rusty-bends-overhaul): a checkpoint covers only a verified common
    // prefix with the required context. Earlier points have no logits row
    // so at least one fresh row must follow them.
    // TODO(rusty-bends-overhaul): rows written with one form of positions never resume a
    // request of the other.
    fn match_prompt(&self, prompt: &[u32], spine: bool, fp8: bool, positions: Positions) -> Resume {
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
        if common == 0 || (spine && !self.spine) || prompt.len() > self.limit() || positions != self.positions {
            return miss;
        }
        // TODO(rusty-bends-overhaul): a restored prefix must have used the
        // same recurrence as a cold request. Every full pair is a safe
        // boundary. Partial hits must leave only serial work in the suffix.
        // Otherwise resume from the last complete pair, or start over.
        let compatible = common == prompt.len()
            || (common.is_multiple_of(INTERVAL) && self.odd)
            // Long prompts can resume on a complete pair or at the exact
            // end only. A new tail could change a partial tile's recurrence.
            || (!self.long && super::runtime::batched_prefix(common, fp8)
                == super::runtime::batched_prefix(prompt.len(), fp8));
        if common == self.ids.len() && compatible {
            let mut pos = common;
            while pos < prompt.len() {
                pos += super::runtime::prompt_width(prompt.len() - pos);
            }
            if pos <= self.limit() {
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
            .filter(|(_, n)| {
                *n > 0
                    && *n <= common
                    && *n < prompt.len()
                    && (!self.long || self.ids.len() - n <= MARKS * INTERVAL)
            })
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
            count += 1;
            if l.long() && name.starts_with('L') {
                if f.bytes != super::LONG * 2048
                    || f.offset + f.bytes > l.weight_bytes + l.pinned_kv
                {
                    return Err("invalid in-place prefix bank".into());
                }
                continue;
            }
            let rows = if l.long() { super::RING } else { KV_CHUNK };
            if f.bytes != rows * 2048 {
                return Err("unexpected prefix KV height".into());
            }
        }
        history.push((
            slab.subspan(f.offset, f.bytes)?,
            area.subspan(off, f.bytes)?,
        ));
        off = off.checked_add(f.bytes).ok_or("prefix history overflow")?;
    }
    // TODO(rusty-bends-overhaul): a seed prefix holds every target cache and
    // no drafter cache, so a seed and a K=0 request share one saved prefix.
    let drafter = if l.seed { 0 } else { DRAFT_LAYERS };
    if count != 2 * (LAYERS / 4 + drafter) {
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
        // The model arena places layers in tensor-name order, which may
        // differ from numeric order. Save and restore a bank in the same
        // physical order, without copying gaps belonging to other banks.
        for (label, n) in [("S_out", RECURRENT), ("cs_out", CONV)] {
            let mut sources = vec![];
            for layer in (0..LAYERS).filter(|i| (i + 1) % 4 != 0) {
                sources.push(view.part(&format!("L{layer}_{label}"), n)?);
            }
            sources.sort_by_key(|a| a.address());
            for a in sources {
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

// TODO(rusty-bends-overhaul): both sides of a rectangular transfer must
// enumerate the original spans exactly, including the last row. Padding
// between layers remains owned by the other state and is never copied.
fn rectangle(slab: Span, rows: &[(Span, Span)], width: u64, restore: bool) -> Result<EdmaTransfer> {
    if rows.len() != GDN_LAYERS || !matches!(width, RECURRENT | CONV) {
        return Err("bad checkpoint height or width".into());
    }
    let extent = |dst: bool| -> Result<(Span, u32)> {
        let row = |i: usize| if dst { rows[i].1 } else { rows[i].0 };
        let base = row(0).address();
        let pitch = row(1)
            .address()
            .checked_sub(base)
            .ok_or("reversed layers")?;
        if pitch < width {
            return Err("overlapping checkpoint rows".into());
        }
        let size = pitch
            .checked_mul((GDN_LAYERS - 1) as u64)
            .and_then(|n| n.checked_add(width))
            .ok_or("checkpoint stride overflow")?;
        let region = slab.subspan(
            base.checked_sub(slab.address()).ok_or("outside state")?,
            size,
        )?;
        for i in 0..GDN_LAYERS {
            if region.subspan(i as u64 * pitch, width)? != row(i) {
                return Err(format!("nonuniform checkpoint row {i} at width {width}").into());
            }
        }
        Ok((region, pitch.try_into()?))
    };
    let (a, from) = extent(restore)?;
    let (b, to) = extent(!restore)?;
    Ok(EdmaTransfer::pitched(
        a,
        b,
        GDN_LAYERS as u32,
        width.try_into()?,
        [from, to],
        Element::Bf16,
    )?)
}

fn frame_programs(s: &mut DagSession, slab: Span, frame: &[(Span, Span)]) -> Result<Copies> {
    if frame.len() != 2 * GDN_LAYERS {
        return Err("missing recurrent state".into());
    }
    let (state, conv) = frame.split_at(GDN_LAYERS);
    // The two outer spans can overlap even though the individual rows
    // cannot. Drain each copy separately before submitting the other.
    let mut make = |restore| -> Result<Vec<PreparedDag>> {
        // The enclosing ranges overlap, so drain each before the next.
        let mut programs = Vec::with_capacity(2);
        for (rows, width) in [(state, RECURRENT), (conv, CONV)] {
            let op = Operation::Edma(rectangle(slab, rows, width, restore)?);
            let pg = s.prepare(|_| Ok(vec![Node { op, after: vec![] }]))?;
            s.verify_program(&pg)?;
            programs.push(pg);
        }
        Ok(programs)
    };
    Ok(Copies {
        backup: make(false)?,
        restore: make(true)?,
    })
}

fn prepare_history(s: &mut DagSession, moves: &[(Span, Span)]) -> Result<Copies> {
    let mut make = |restore: bool| -> Result<Vec<PreparedDag>> {
        let mut batches = vec![];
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
        let history = prepare_history(s, &m.history)?;
        let finished = [
            frame_programs(s, slab, &m.layers[0])?,
            frame_programs(s, slab, &m.layers[1])?,
        ];
        let points = m
            .marks
            .iter()
            .map(|frame| frame_programs(s, slab, frame))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(Self {
            finished,
            history,
            points,
            saved: Saved {
                long: l.long(),
                ..Saved::default()
            },
            pending: [0; MARKS],
        }))
    }
    // TODO(rusty-bends-overhaul): retire the in-place KV index *before*
    // any writer, including an uncached or interrupted image request.
    pub(super) fn retire(&mut self) {
        self.saved.retain_before(0);
    }
    pub(super) fn resume(
        &mut self,
        s: &mut DagSession,
        lease: &Lease,
        ids: &[u32],
        spine: bool,
        fp8: bool,
        positions: Positions,
    ) -> Result<Resume> {
        let r = self.saved.match_prompt(ids, spine, fp8, positions);
        if r.rows > 0 {
            let entry = match r.point {
                Some(i) => &self.points[i],
                None => &self.finished[r.odd as usize],
            };
            copy_batches(s, lease, &entry.restore)?;
            copy_batches(s, lease, &self.history.restore)?;
        }
        self.pending = self.saved.marks.map(|n| if n <= r.rows { n } else { 0 });
        self.saved.retain_before(r.rows);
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
        positions: Positions,
    ) -> Result<()> {
        self.saved = Saved {
            long: self.saved.long,
            ..Saved::default()
        };
        copy_batches(s, lease, &self.finished[odd as usize].backup)?;
        copy_batches(s, lease, &self.history.backup)?;
        self.saved = Saved {
            long: self.saved.long,
            ids: ids.into(),
            positions,
            odd,
            spine,
            marks: self.pending,
        };
        Ok(())
    }
    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        for entry in self
            .finished
            .iter()
            .chain(&self.points)
            .chain([&self.history])
        {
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
    fn rows_of_one_form_of_positions_never_resume_the_other() {
        for (saved, asked) in [(Positions::Native, Positions::Long), (Positions::Long, Positions::Native)] {
            let x = Saved { long: true, ids: vec![5; 4096], positions: saved, ..Saved::default() };
            assert_eq!(x.match_prompt(&[5; 4096], false, false, asked).rows, 0);
            assert_eq!(x.match_prompt(&[5; 4096], false, false, saved).rows, 4096);
        }
    }
    #[test]
    fn long_kv_survives_repeated_hits_until_the_first_overwrite() {
        let mut x = Saved {
            long: true,
            ids: vec![42; 20_619],
            positions: Positions::Native,
            odd: false,
            spine: true,
            marks: [19_456, 19_968, 20_480],
        };
        for spine in [true, false, true] {
            let hit = x.match_prompt(&vec![42; 20_619], spine, false, Positions::Native);
            assert_eq!(hit.rows, 20_619);
            x.retain_before(hit.rows);
        }
        let shorter = x.match_prompt(&vec![42; 20_618], true, false, Positions::Native);
        assert_eq!(shorter.rows, 20_480);
        x.retain_before(shorter.rows);
        assert!(x.ids.is_empty());
        assert_eq!(x.marks, [0; MARKS]);
        assert!(x.long);
    }

    #[test]
    fn interrupted_write_never_relabels_the_old_entry() {
        let mut saved = Saved {
            ids: vec![77; 1800],
            positions: Positions::Native,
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
        assert_eq!(saved.match_prompt(&vec![77; 1600], true, true, Positions::Native).rows, 1024);
        assert_eq!(saved.match_prompt(&saved.ids, true, true, Positions::Native).rows, 1800);
        assert_eq!(saved.marks, [512, 1024, 0]);
    }

    #[test]
    fn exact_prefix_and_suffix_bounds() {
        let mut x = Saved {
            long: false,
            ids: vec![17; 385],
            positions: Positions::Native,
            odd: true,
            spine: false,
            marks: [0; MARKS],
        };
        assert_eq!(x.match_prompt(&[17; 385], true, true, Positions::Native).rows, 0);
        assert_eq!(x.match_prompt(&[17; 385], false, true, Positions::Native).rows, 385);
        assert_eq!(x.match_prompt(&[17; 384], false, true, Positions::Native).rows, 0);
        x.spine = true;
        assert_eq!(x.match_prompt(&[17; 416], true, true, Positions::Native).rows, 385);
        assert_eq!(x.match_prompt(&[17; 640], true, true, Positions::Native).rows, 0);
        assert_eq!(x.match_prompt(&[17; 4095], false, true, Positions::Native).rows, 0);
        assert!(x.match_prompt(&[17; 416], false, true, Positions::Native).odd);
        x.ids[300] = 18;
        let m = x.match_prompt(&[17; 500], false, true, Positions::Native);
        assert_eq!((m.common, m.rows), (300, 0));
    }

    #[test]
    fn bf16_partial_pairs_never_restore_the_wrong_arithmetic() {
        for (n, total, want) in [
            (256, 385, 0),
            (385, 479, 385),
            (479, 480, 0),
            (480, 511, 0),
            (512, 897, 512),
            (897, 991, 897),
            (991, 992, 512),
        ] {
            let saved = Saved {
                long: false,
                ids: vec![7; n],
                positions: Positions::Native,
                odd: n != 256,
                spine: true,
                marks: [if n > INTERVAL { INTERVAL } else { 0 }, 0, 0],
            };
            for spine in [false, true] {
                let hit = saved.match_prompt(&vec![7; total], spine, false, Positions::Native);
                assert_eq!(hit.rows, want, "BF16 extension {n} to {total}");
                assert_eq!(saved.match_prompt(&saved.ids, spine, false, Positions::Native).rows, n);
            }
        }
    }

    #[test]
    fn extensions_cannot_cross_a_change_of_recurrence() {
        for (length, total, want) in [
            (68, 95, 68),
            (95, 96, 0),
            (128, 161, 0),
            (161, 191, 161),
            (192, 256, 0),
            (256, 385, 256),
            (416, 448, 0),
            (448, 512, 0),
            (512, 1024, 512),
            (721, 1025, 512),
            (1024, 1025, 1024),
            (2049, 2560, 2048),
        ] {
            let mut s = Saved {
                long: false,
                ids: vec![7; length],
                positions: Positions::Native,
                odd: length % INTERVAL == 0 || length % INTERVAL > stagger::ROWS,
                spine: true,
                marks: [0; MARKS],
            };
            if length > INTERVAL {
                s.marks[0] = (length - 1) / INTERVAL * INTERVAL;
            }
            for spine in [false, true] {
                let hit = s.match_prompt(&vec![7; total], spine, true, Positions::Native);
                assert_eq!(hit.rows, want, "extension {length} to {total}");
                assert_eq!(hit.common, length);
                assert_eq!(s.match_prompt(&s.ids, spine, true, Positions::Native).rows, length);
            }
        }
    }

    #[test]
    fn partial_hit_requires_an_earlier_usable_exact_prefix() {
        let mut x = Saved {
            long: false,
            ids: vec![3; 2121],
            positions: Positions::Native,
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
            let a = x.match_prompt(&r, true, true, Positions::Native);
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
            assert_eq!(x.match_prompt(&vec![3; n], false, true, Positions::Native).rows, want);
        }
        x.spine = false;
        assert_eq!(x.match_prompt(&vec![3; 2100], true, true, Positions::Native).rows, 0);
        assert_eq!(x.match_prompt(&vec![3; 2100], false, true, Positions::Native).rows, 2048);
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
            // The same named tensor must use the same backup offset in
            // either parity. Intermediate saves always use the odd bank.
            for (label, n) in [("S_out", RECURRENT), ("cs_out", CONV)] {
                for i in (0..LAYERS).filter(|i| (i + 1) % 4 != 0) {
                    let name = format!("L{i}_{label}");
                    let mut offsets = Vec::new();
                    for odd in [false, true] {
                        let src = l.bind(a, stagger::ROWS as u32, odd)?.part(&name, n)?;
                        let find = |pairs: &[(Span, Span)]| {
                            pairs.iter().find(|p| p.0 == src).unwrap().1.address()
                        };
                        let offset = find(&m.layers[odd as usize]);
                        offsets.push(offset);
                        if odd {
                            for (j, mark) in m.marks.iter().enumerate() {
                                assert_eq!(find(mark), offset + (1 + j as u64) * FRAME);
                            }
                        }
                    }
                    assert_eq!(offsets[0], offsets[1]);
                }
            }
            let mut save = vec![];
            for frame in m.marks.iter().chain(&m.layers) {
                for (part, n) in frame.chunks_exact(GDN_LAYERS).zip([RECURRENT, CONV]) {
                    for reverse in [false, true] {
                        assert_eq!(
                            rectangle(a, part, n, reverse)?.bytes(),
                            n * GDN_LAYERS as u64
                        );
                        let mut bad = part.to_vec();
                        bad.swap(0, 1);
                        assert!(rectangle(a, &bad, n, reverse).is_err());
                        bad = part.to_vec();
                        bad[GDN_LAYERS - 1].0 = bad[0].0;
                        assert!(rectangle(a, &bad, n, reverse).is_err());
                        assert!(rectangle(a, &bad[1..], n, reverse).is_err());
                        bad = part.to_vec();
                        bad[1].1 = bad[0].1;
                        assert!(rectangle(a, &bad, n, reverse).is_err());
                    }
                }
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

    #[test]
    fn a_seed_prefix_saves_every_target_cache_and_no_drafter_cache() -> Result<()> {
        for fp8 in [false, true] {
            for ctx in [KV_CHUNK, super::super::LONG] {
                let (s, mut d) = super::super::tests::model(fp8);
                super::super::plan_context(&mut d, ctx)?;
                let gs = super::super::seed_graphs(&s, ctx);
                let mut l = Layout::plan_seed(&gs, true)?;
                let a = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
                let m = mapping(&l, a)?;
                assert_eq!(m.marks.len(), MARKS);
                let backup = a.subspan(l.fields[BACKUP].offset, l.fields[BACKUP].bytes)?;
                // Each saved range is live state outside the backup, and
                // each copy is its own part of the backup.
                let mut saved = vec![];
                for (i, &(src, dst)) in m.layers[0]
                    .iter()
                    .chain(m.marks.iter().flatten())
                    .chain(&m.history)
                    .enumerate()
                {
                    assert!(!src.overlaps(backup), "{i}");
                    assert!(
                        dst.address() >= backup.address()
                            && dst.address() + dst.bytes() <= backup.address() + backup.bytes()
                    );
                    assert_eq!(src.bytes(), dst.bytes());
                    assert!(saved.iter().all(|&z| !dst.overlaps(z)), "{i}");
                    saved.push(dst);
                }
                // A short prefix copies the target's eight cache pairs. A
                // long one keeps them in place. Neither has a drafter cache.
                let caches = l
                    .fields
                    .iter()
                    .filter(|(name, _)| name.ends_with("cache"))
                    .collect::<Vec<_>>();
                assert_eq!(caches.len(), 2 * (LAYERS / 4));
                assert!(caches.iter().all(|(name, _)| name.starts_with('L')));
                let copied = m
                    .history
                    .iter()
                    .filter(|(src, _)| caches.iter().any(|(_, f)| {
                        src.address() == a.address() + f.offset && src.bytes() == f.bytes
                    }))
                    .count();
                assert_eq!(copied, if ctx == KV_CHUNK { caches.len() } else { 0 });
                // The same reservation serves a drafter-backed layout only
                // with its five drafter cache pairs, and a seed only without.
                let full = Layout::plan(&super::super::graphs(&s, &d), true)?;
                let wide = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, full.bytes)?.backing();
                assert!(mapping(&full, wide).is_ok());
                assert!(size(&l)? < size(&full)?);
                l.seed = false;
                assert!(mapping(&l, a).is_err());
                let mut marked = Layout::plan(&super::super::graphs(&s, &d), true)?;
                marked.seed = true;
                assert!(mapping(&marked, wide).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn a_seed_and_a_plain_request_share_one_saved_prefix() {
        // A seed saves and resumes without a drafter context, as K=0 does.
        let x = Saved {
            long: false,
            ids: vec![3; 600],
            positions: Positions::Native,
            odd: true,
            spine: false,
            marks: [0; MARKS],
        };
        assert_eq!(x.match_prompt(&vec![3; 600], false, false, Positions::Native).rows, 600);
        assert_eq!(x.match_prompt(&vec![3; 600], true, false, Positions::Native).rows, 0);
    }
}

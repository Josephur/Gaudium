//! Clear only mutable Direct state. A sealed zero source lives for the session.
use super::*;
use g2cf_exec::{packets::dag::EdmaTransfer, tpc::Element};

pub(in super::super) const BYTES: u64 = 64 << 20;

pub(in super::super) struct Reset {
    dags: Vec<PreparedDag>,
    regular: usize,
    zero: ResidentBuffer,
    /// The clears of the K/V rows, which follow the regular ones.
    rows: usize,
}

// The initial clear also covers the K/V rows, the target workspace and all fixed gather
// outputs. Every later request starts with the recurrent state behind the rows, fresh input
// IDs and any external drafter regions. A host seed has none. The rows stay as they are: a step
// reads those before its cursor only, as after a resume, and a prompt that a request drops may
// still be on its way from there to host memory. After a request that did not end cleanly they are
// cleared too ([`super::old_rows`]).
// TODO(rusty-bends-overhaul): the reset boundary includes all replay
// state, IDs and drafter ranges with or without fixed gather planes, and no K/V row.
fn ranges(
    model: Span,
    ids: Span,
    scratch: Span,
    weights: u64,
    kv: u64,
    offset: u64,
    draft: &[Span],
) -> Result<(Vec<Span>, usize)> {
    let start = weights.checked_add(kv).ok_or("target reset boundary overflow")?;
    if weights == 0
        || kv == 0
        || start >= offset
        || offset > model.bytes()
        || !weights.is_multiple_of(CACHE_LINE)
        || !start.is_multiple_of(CACHE_LINE)
        || !offset.is_multiple_of(CACHE_LINE)
    {
        return Err("invalid target reset boundary".into());
    }
    let state = model.subspan(start, offset - start)?;
    let mut spans = vec![state, ids];
    spans.extend(draft);
    let once = spans.len();
    spans.push(model.subspan(weights, kv)?);
    spans.push(scratch);
    if offset < model.bytes() {
        spans.push(model.subspan(offset, model.bytes() - offset)?);
    }
    Ok((spans, once))
}

// TODO(rusty-bends-overhaul): the destination ranges are disjoint aligned
// mutable storage. Every write reads an immutable prefix of the zero slab.
fn split(zero: Span, spans: &[Span]) -> Result<Vec<(Span, Span)>> {
    if !zero.address().is_multiple_of(CACHE_LINE)
        || !zero.bytes().is_multiple_of(CACHE_LINE)
        || zero.bytes() == 0
        || spans.is_empty()
    {
        return Err("invalid reset source or destination list".into());
    }
    let mut plan = vec![];
    for (i, &span) in spans.iter().enumerate() {
        if !span.address().is_multiple_of(CACHE_LINE)
            || span.bytes() == 0
            || !span.bytes().is_multiple_of(CACHE_LINE)
            || span.overlaps(zero)
            || spans[..i].iter().any(|&d| span.overlaps(d))
        {
            return Err("invalid or overlapping Direct reset spans".into());
        }
        let mut at = 0;
        while at < span.bytes() {
            let len = (span.bytes() - at).min(zero.bytes());
            plan.push((zero.subspan(0, len)?, span.subspan(at, len)?));
            at += len;
        }
    }
    Ok(plan)
}
// TODO(rusty-bends-overhaul): only the K/V rows, whole scratch and gathered K/V
// planes can skip the per-request clear. The gather rewrites every slot
// including padding. The replay rings always reset.
fn partition(plan: &[(Span, Span)], once: &[Span]) -> Result<usize> {
    let initial = |dst: Span| once.iter().any(|s| s.contains(dst));
    let regular = plan.partition_point(|&(_, dst)| !initial(dst));
    if regular == 0
        || once.is_empty()
        || plan[..regular].iter().any(|&(_, d)| initial(d))
        || plan[regular..].iter().any(|&(_, d)| !initial(d))
        || once.iter().any(|s| {
            plan[regular..]
                .iter()
                .filter(|(_, d)| s.contains(*d))
                .map(|(_, d)| d.bytes())
                .sum::<u64>()
                != s.bytes()
        })
    {
        return Err("invalid per-request clear spans".into());
    }
    Ok(regular)
}

/// How many of the clears behind the regular ones are those of the K/V rows `kv`: they come first.
// TODO(rusty-bends-overhaul): they cover every row, and nothing else.
fn rows_of(once: &[(Span, Span)], kv: Span) -> usize {
    once.iter().take_while(|(_, d)| kv.contains(*d)).count()
}

/// Clears `spans` once, from the zeros at `zero`, by one program after the other that lasts no longer than
/// that: a load of several lanes has no command pages to keep them.
// TODO(rusty-bends-overhaul): every byte of the spans is written, and nothing else.
pub(super) fn once(s: &mut Session<'_, '_>, zero: Span, spans: &[Span]) -> Result<()> {
    for (from, to) in split(zero, spans)? {
        s.lease.before_program()?;
        let copy = EdmaTransfer::linear(from, to, to.bytes().try_into()?, Element::U32)?;
        let programs = crate::engine::direct_prefix::copy_programs(s.s, &[copy])?;
        let ran = super::settle::run(s.s, &programs);
        crate::engine::direct_prefix::release(s.s, programs)?;
        ran?;
    }
    Ok(())
}

impl Reset {
    pub(super) fn new<const N: usize>(
        s: &mut Session<'_, '_>,
        draft: [Span; N],
        areas: [ResidentBuffer; N],
    ) -> Result<Self> {
        Self::build(s.s, s.lease, s.buf, s.pairs[0].plan, &draft, &areas)
    }
    pub(in super::super) fn target(
        session: &mut DagSession,
        lease: &Lease,
        buf: Buffers,
        plan: &RowsPlan,
    ) -> Result<Self> {
        Self::build(session, lease, buf, plan, &[], &[])
    }
    fn build<const N: usize>(
        session: &mut DagSession,
        lease: &Lease,
        buf: Buffers,
        target: &RowsPlan,
        draft: &[Span; N],
        areas: &[ResidentBuffer; N],
    ) -> Result<Self> {
        let layout = &target.layout;
        for (u, b) in draft.iter().copied().zip(areas) {
            if !b.span().contains(u) {
                return Err("unowned draft reset region".into());
            }
        }
        let (spans, once) = ranges(
            buf.model.span(),
            buf.ids.span(),
            buf.scratch.span(),
            layout.weights,
            layout.kv,
            layout.gather_offset,
            draft,
        )?;
        lease.before_program()?;
        let zero = session.alloc_hbm(BYTES)?;
        if buf.model.span().overlaps(zero.span())
            || areas.iter().any(|m| m.span().overlaps(zero.span()))
        {
            return Err("reset source overlaps persistent storage".into());
        }
        let plan = split(zero.span(), &spans)?;
        let regular = partition(&plan, &spans[once..])?;
        // TODO(rusty-bends-overhaul): a rejected readback or clear owns the
        // current transfer as well as all previously verified transfers.
        let kv = buf.model.span().subspan(layout.weights, layout.kv)?;
        let mut init = Self { zero, dags: Vec::with_capacity(plan.len()), regular, rows: rows_of(&plan[regular..], kv) };
        let prepared = (|| -> Result<()> {
            for &(src, dst) in &plan {
                let copy = EdmaTransfer::linear(src, dst, dst.bytes().try_into()?, Element::U32)?;
                let dag = session
                    .prepare_edma_pipeline_host_clear(|_| {
                        Ok(vec![Node {
                            op: Operation::Edma(copy),
                            after: vec![],
                        }])
                    })
                    .map_err(|e| {
                        format!(
                            "prepare reset #{} ({}) failed: {e}",
                            init.dags.len(),
                            dst.bytes()
                        )
                    })?;
                init.dags.push(dag);
                let dag = init.dags.last().ok_or("missing reset program")?;
                if dag.uses_compact_mme() || dag.edma_workers() == 0 || dag.increments() == 0 {
                    return Err("reset missing eDMA".into());
                }
                session.verify_program(dag)?;
            }
            let page = vec![0u8; 8 << 20];
            for offset in (0..BYTES).step_by(page.len()) {
                lease.before_program()?;
                session.upload_range(zero, offset, &page)?;
                if session.download_range(zero, offset, page.len() as u64)? != page {
                    return Err("nonzero reset source".into());
                }
            }
            init.clear(session, lease, 0..init.dags.len())?;
            Ok(())
        })();
        if let Err(e) = prepared {
            return super::super::cleanup::finish(
                Err(e),
                "release incomplete reset",
                init.release(session),
            );
        }
        Ok(init)
    }
    /// [`BYTES`] zeros, which stay when the programs are released.
    pub(super) fn zero(&self) -> Span {
        self.zero.span()
    }
    pub(super) fn run(&self, s: &mut Session<'_, '_>) -> Result<()> {
        self.reset(s.s, s.lease)
    }
    pub(in super::super) fn reset(&self, session: &mut DagSession, lease: &Lease) -> Result<()> {
        self.clear(session, lease, 0..self.regular)
    }
    /// The K/V rows alone, between two requests ([`super::old_rows`]).
    pub(super) fn rows(&self, s: &mut Session<'_, '_>) -> Result<()> {
        self.clear(s.s, s.lease, self.regular..self.regular + self.rows)
    }
    /// Both.
    pub(in super::super) fn whole(&self, session: &mut DagSession, lease: &Lease) -> Result<()> {
        self.clear(session, lease, 0..self.regular + self.rows)
    }
    pub(in super::super) fn release(self, session: &mut DagSession) -> Result<()> {
        super::super::cleanup::release_all(self.dags, |dag| session.release(dag))
    }
    fn clear(&self, session: &mut DagSession, lease: &Lease, copies: std::ops::Range<usize>) -> Result<()> {
        lease.before_program()?;
        let seq = self.dags[copies].iter().collect::<Vec<_>>();
        let reports = session.run_sequence(&seq)?;
        if reports.len() != seq.len() {
            return Err("missing eDMA report".into());
        }
        for r in reports {
            if (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, 0)
                || self.zero.bytes() != BYTES
            {
                return Err("unexpected reset report".into());
            }
        }
        Ok(())
    }
    pub(super) fn verify(&self, s: &mut Session<'_, '_>) -> Result<()> {
        for dag in &self.dags {
            s.s.verify_program(dag)?;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reset_covers_the_exact_mutable_ranges_once() {
        let whole = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let zero = whole.subspan(0, 512).unwrap();
        let a = whole.subspan(768, 1152).unwrap();
        let b = whole.subspan(2048, 512).unwrap();
        let plan = split(zero, &[a, b]).unwrap();
        assert_eq!(plan.len(), 4);
        for ((src, dst), (addr, len)) in
            plan.iter()
                .zip([(768, 512), (1280, 512), (1792, 128), (2048, 512)])
        {
            assert_eq!((src.address(), src.bytes()), (whole.address(), len));
            assert_eq!((dst.address() - whole.address(), dst.bytes()), (addr, len));
        }
        for bounds in [
            vec![],
            vec![a, a],
            vec![b, zero],
            vec![a, whole.subspan(1536, 512).unwrap()],
            vec![whole.subspan(768, 129).unwrap()],
            vec![whole.subspan(769, 128).unwrap()],
        ] {
            assert!(split(zero, &bounds).is_err());
        }
    }

    #[test]
    fn scratch_only_gathers_keep_ids_in_the_request_reset() {
        let all = Arena::hbm(0x1001_6000_0000_0000, 8192).unwrap().backing();
        let zero = all.subspan(0, 512).unwrap();
        let model = all.subspan(512, 2048).unwrap();
        let ids = all.subspan(2560, 128).unwrap();
        let draft = [all.subspan(2688, 256).unwrap()];
        let scratch = all.subspan(3072, 4096).unwrap();
        for offset in [1536, model.bytes()] {
            for extra in [&[][..], &draft[..]] {
                let (spans, once) = ranges(model, ids, scratch, 512, 256, offset, extra).unwrap();
                let plan = split(zero, &spans).unwrap();
                let regular = partition(&plan, &spans[once..]).unwrap();
                let mut every = vec![model.subspan(768, offset - 768).unwrap(), ids];
                every.extend(extra);
                assert_eq!(plan[..regular], split(zero, &every).unwrap());
                let kv = model.subspan(512, 256).unwrap();
                let rows = rows_of(&plan[regular..], kv);
                assert_eq!(plan[regular..regular + rows], split(zero, &[kv]).unwrap());
                assert_eq!(spans[once..once + 2], [model.subspan(512, 256).unwrap(), scratch]);
                assert_eq!(spans.len() - once, 2 + usize::from(offset < model.bytes()));
            }
        }
        for offset in [0, 512, 768, 1025, 2176] {
            assert!(ranges(model, ids, scratch, 512, 256, offset, &[]).is_err());
        }
        for kv in [0, 100, u64::MAX] {
            assert!(ranges(model, ids, scratch, 512, kv, 1536, &[]).is_err());
        }
    }

    #[test]
    fn only_complete_scratch_and_gather_planes_are_load_only() {
        let whole = Arena::hbm(0x1001_6000_0000_0000, 8192).unwrap().backing();
        let zero = whole.subspan(0, 512).unwrap();
        let state = whole.subspan(512, 1152).unwrap();
        let scratch = whole.subspan(1664, 2176).unwrap();
        let io = whole.subspan(3840, 128).unwrap();
        let draft = whole.subspan(3968, 1536).unwrap();
        let gathers = whole.subspan(5504, 1664).unwrap();
        let mut plan = split(zero, &[state, io, draft, scratch, gathers]).unwrap();
        let once = [scratch, gathers];
        let count = partition(&plan, &once).unwrap();
        assert_eq!(&plan[..count], split(zero, &[state, io, draft]).unwrap());
        assert_eq!(&plan[count..], split(zero, &once).unwrap());
        assert!(partition(&plan, &[scratch]).is_err());
        assert!(partition(&plan, &[]).is_err());
        assert!(partition(&plan[..plan.len() - 1], &once).is_err());
        assert!(partition(&plan[count..], &once).is_err());
        plan.swap(count, 1);
        assert!(partition(&plan, &once).is_err());
    }
}

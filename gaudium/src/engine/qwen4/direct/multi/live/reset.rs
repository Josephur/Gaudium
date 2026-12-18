//! Clear only mutable Direct state. A sealed zero source lives for the session.
use super::*;
use g2cf_exec::{packets::dag::EdmaTransfer, tpc::Element};

pub(super) const BYTES: u64 = 64 << 20;

pub(super) struct Reset {
    dags: Vec<PreparedDag>,
    regular: usize,
    zero: ResidentBuffer,
}

fn ranges(buffers: Buffers, weights: u64, draft: [Span; 3]) -> Result<Vec<Span>> {
    if weights == 0 || weights >= buffers.model.bytes() || !weights.is_multiple_of(CACHE_LINE) {
        return Err("invalid target weight boundary".into());
    }
    let tail = buffers
        .model
        .span()
        .subspan(weights, buffers.model.bytes() - weights)?;
    let mut spans = vec![tail, buffers.scratch.span(), buffers.ids.span()];
    spans.extend(draft);
    Ok(spans)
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
// TODO(rusty-bends-overhaul): target scratch holds only temporary activations.
// Producers overwrite live rows before use. Keep KV, replay, I/O and all
// drafter buffers in the per-request prefix even when the width changes.
fn partition(plan: &mut [(Span, Span)], scratch: Span) -> Result<usize> {
    plan.sort_by_key(|&(_, dst)| scratch.contains(dst));
    let regular = plan.partition_point(|&(_, dst)| !scratch.contains(dst));
    if regular == 0
        || plan[regular..].iter().map(|&(_, d)| d.bytes()).sum::<u64>() != scratch.bytes()
    {
        return Err("invalid per-request clear spans".into());
    }
    Ok(regular)
}

impl Reset {
    pub(super) fn new(
        s: &mut Session<'_, '_>,
        draft: [Span; 3],
        areas: [ResidentBuffer; 3],
    ) -> Result<Self> {
        for (u, b) in draft.into_iter().zip(areas) {
            if !b.span().contains(u) {
                return Err("unowned draft reset region".into());
            }
        }
        let spans = ranges(s.buf, s.pairs[0].plan.layout.weights, draft)?;
        s.lease.verify()?;
        let zero = s.s.alloc_hbm(BYTES)?;
        if s.buf.model.span().overlaps(zero.span())
            || areas.iter().any(|m| m.span().overlaps(zero.span()))
        {
            return Err("reset source overlaps persistent storage".into());
        }
        let mut plan = split(zero.span(), &spans)?;
        let regular = partition(&mut plan, s.buf.scratch.span())?;
        let mut dags = Vec::with_capacity(plan.len());
        for &(src, dst) in &plan {
            let copy = EdmaTransfer::linear(src, dst, dst.bytes().try_into()?, Element::U32)?;
            let dag =
                s.s.prepare_edma_pipeline_host_clear(|_| {
                    Ok(vec![Node {
                        op: Operation::Edma(copy),
                        after: vec![],
                    }])
                })
                .map_err(|e| {
                    format!(
                        "prepare reset #{} ({}) failed: {e}",
                        dags.len(),
                        dst.bytes()
                    )
                })?;
            if dag.uses_compact_mme() || dag.edma_workers() == 0 || dag.increments() == 0 {
                return Err("reset missing eDMA".into());
            }
            s.s.verify_program(&dag)?;
            dags.push(dag);
        }
        let init = Self {
            zero,
            dags,
            regular,
        };
        let page = vec![0u8; 8 << 20];
        for offset in (0..BYTES).step_by(page.len()) {
            s.lease.verify()?;
            s.s.upload_range(zero, offset, &page)?;
            if s.s.download_range(zero, offset, page.len() as u64)? != page {
                return Err("nonzero reset source".into());
            }
        }
        init.clear(s, init.dags.len())?;
        Ok(init)
    }
    pub(super) fn run(&self, s: &mut Session<'_, '_>) -> Result<()> {
        self.clear(s, self.regular)
    }
    fn clear(&self, s: &mut Session<'_, '_>, copies: usize) -> Result<()> {
        s.lease.verify()?;
        let seq = self.dags[..copies].iter().collect::<Vec<_>>();
        let reports = s.s.run_sequence(&seq)?;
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
    fn only_complete_target_scratch_is_load_only() {
        let whole = Arena::hbm(0x1001_6000_0000_0000, 8192).unwrap().backing();
        let zero = whole.subspan(0, 512).unwrap();
        let state = whole.subspan(512, 1152).unwrap();
        let scratch = whole.subspan(1664, 2176).unwrap();
        let io = whole.subspan(3840, 128).unwrap();
        let draft = whole.subspan(3968, 1536).unwrap();
        let mut plan = split(zero, &[state, scratch, io, draft]).unwrap();
        let count = partition(&mut plan, scratch).unwrap();
        assert_eq!(&plan[..count], split(zero, &[state, io, draft]).unwrap());
        assert_eq!(&plan[count..], split(zero, &[scratch]).unwrap());
        assert!(partition(&mut plan, whole.subspan(1664, 2304 + 128).unwrap()).is_err());
        assert!(partition(&mut plan[..count], scratch).is_err());
        assert!(partition(&mut split(zero, &[scratch]).unwrap(), scratch).is_err());
    }
}

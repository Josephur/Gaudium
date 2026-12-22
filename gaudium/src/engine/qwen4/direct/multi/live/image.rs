//! Host vision for the replay owner. A projected prompt tile enters the
//! same target program after the token lookups. PLE still sees the pad IDs.
use super::*;
use crate::engine::qwen4::direct::decode::PickRejected;
use crate::vision::{
    host_vit::{HostEncodeOutcome, HostVision},
    mrope::{layout_prompt, mrope_rows},
    PreparedImage, PromptLayout, VisionReport, VisionSpec,
};

pub(super) const ROWS: usize = 8;
const ROW: usize = 2048 * 2;
const STREAMS: usize = 4;

// TODO(rusty-bends-overhaul): split only the eight zero-WD embedding
// lookups. All expert offsets and outputs of the original program survive.
pub(super) fn split_lookup<'a>(section: &mut Section<'a>, rows: u64) -> Result<&'a [Work]> {
    let gather = point::contract("gather_fwd_bf16").ok_or("missing token gather")?;
    if rows != ROWS as u64 || section.ops.len() <= ROWS || section.labels.len() != section.ops.len()
    {
        return Err("invalid Direct image section".into());
    }
    for i in 0..ROWS {
        if section.labels[i] != format!("embed_{i}")
            || !matches!(&section.ops[i], Work::Kernel(p, args, _) if p.file == gather.file && args.len() == 3)
            || section.ops[i].wds() != 0
        {
            return Err("Direct image section does not start with row lookups".into());
        }
    }
    let (lookups, body) = section.ops.split_at(ROWS);
    section.ops = body;
    section.labels = &section.labels[ROWS..];
    Ok(lookups)
}

pub(super) struct Tower {
    spec: VisionSpec,
    host: HostVision,
    active: Option<(PromptLayout, usize, VisionReport)>,
}

impl Tower {
    pub(super) fn load(store: &SafetensorsStore, spec: VisionSpec, budget: u64) -> Result<Self> {
        let host = HostVision::load(store, &spec, budget)?;
        Ok(Self {
            spec,
            host,
            active: None,
        })
    }

    pub(super) fn begin(
        &mut self,
        s: &mut Session<'_, '_>,
        model: &ModelSpec,
        prompt: &[i32],
        max_new: u64,
        images: &[PreparedImage],
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<bool> {
        if self.active.is_some() {
            return Err("previous Direct vision request is still active".into());
        }
        if images.is_empty() {
            return Ok(true);
        }
        let grids: Vec<_> = images.iter().map(|img| (img.grid_h, img.grid_w)).collect();
        let layout = layout_prompt(prompt, &grids, &self.spec).map_err(PickRejected)?;
        let n = layout.image_tokens();
        let lo = layout
            .first_image_slot()
            .ok_or("missing Direct vision span")?;
        let hi = crate::core::qwen4::q4_vision_rope_hi_checked(
            prompt.len() as u64,
            max_new,
            crate::vision::vit::ROPE_ROW_MARGIN as u64,
            s.pairs[0].plan.max_ctx,
        )
        .ok_or("invalid Direct vision rotation range")? as usize;
        if hi < prompt.len() || n == 0 || layout.delta > 0 {
            return Err("invalid Direct vision layout".into());
        }
        let start = Instant::now();
        self.host.begin_request(n).map_err(PickRejected)?;
        for (img, span) in images.iter().zip(&layout.spans) {
            s.lease.verify()?;
            if img.n_tokens() != span.len {
                return Err(PickRejected("image span does not match its projection".into()).into());
            }
            if self
                .host
                .encode_image(img, span.emb_row, cancelled)
                .map_err(PickRejected)?
                == HostEncodeOutcome::Cancelled
            {
                return Ok(false);
            }
        }
        let encode_ms = start.elapsed().as_secs_f64() * 1000.;
        let start = Instant::now();
        self.positions(s, model, Some(&layout), lo, hi)?;
        let report = VisionReport {
            images: images.len(),
            patches: images.iter().map(|img| img.n_patches() as u64).sum(),
            image_tokens: n as u64,
            encode_ms,
            rope_ms: start.elapsed().as_secs_f64() * 1000.,
            rope_rows: (hi - lo) as u64,
            rope_delta: layout.delta,
            ..Default::default()
        };
        self.active = Some((layout, hi, report));
        Ok(true)
    }

    // TODO(rusty-bends-overhaul): rewrite only the affected slot interval,
    // including lookahead, in bounded chunks. The same range is restored on
    // every drained exit, including a cancelled run or rejected host pick.
    fn positions(
        &self,
        s: &mut Session<'_, '_>,
        model: &ModelSpec,
        layout: Option<&PromptLayout>,
        lo: usize,
        hi: usize,
    ) -> Result<()> {
        let p = &s.pairs[0];
        if hi as u64 > p.plan.max_ctx || lo >= hi {
            return Err("Direct rotary extent outside the admitted context".into());
        }
        let banks = [p.bindings.bank("rope_c")?, p.bindings.bank("rope_s")?];
        for start in (lo..hi).step_by(4096) {
            s.lease.verify()?;
            let end = (start + 4096).min(hi);
            let (cos, sin) = mrope_rows(
                model.rope_theta,
                model.rotary_dim as usize,
                self.spec.mrope_section,
                start,
                end,
                |slot, sec| layout.map_or(slot as i64, |v| v.position(slot, sec)),
            );
            for (bank, data) in banks.into_iter().zip([cos, sin]) {
                let span = bank.subspan(start as u64 * 512, (end - start) as u64 * 512)?;
                s.buf.put(s.s, span, &data)?;
            }
        }
        Ok(())
    }

    pub(super) fn finish(
        &mut self,
        s: &mut Session<'_, '_>,
        model: &ModelSpec,
    ) -> Result<Option<VisionReport>> {
        self.host.release_request_embeddings();
        let Some((layout, hi, report)) = self.active.take() else {
            return Ok(None);
        };
        let lo = layout.first_image_slot().ok_or("missing image range")?;
        self.positions(s, model, None, lo, hi)?;
        Ok(Some(report))
    }

    pub(super) fn overlaps(&self, pos: usize, n: usize) -> bool {
        self.active.as_ref().is_some_and(|(layout, _, _)| {
            layout
                .spans
                .iter()
                .any(|span| pos < span.end() && span.start < pos + n)
        })
    }

    pub(super) fn residual(
        &self,
        s: &mut Session<'_, '_>,
        pos: usize,
        ids: &[i32],
    ) -> Result<Vec<u8>> {
        let (layout, _, _) = self.active.as_ref().ok_or("missing projected rows")?;
        let table = s.pairs[0].bindings.bank("embed_table")?;
        projected(
            layout,
            pos,
            ids,
            |row| Ok(self.host.embeddings_bytes_slice(row, 1)?.to_vec()),
            |id| {
                s.buf
                    .read(s.s, table.subspan(id as u64 * ROW as u64, ROW as u64)?)
            },
        )
    }
}

// TODO(rusty-bends-overhaul): each projected or ordinary embedding fills
// the same four streams of exactly one row. Padding cannot reuse image rows
// outside the prompt, and never advances the committed context.
fn projected(
    layout: &PromptLayout,
    pos: usize,
    ids: &[i32],
    mut image: impl FnMut(usize) -> Result<Vec<u8>>,
    mut text: impl FnMut(i32) -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    if ids.len() != ROWS
        || pos >= layout.prompt_len()
        || ids.iter().any(|&id| !(0..VOCAB as i32).contains(&id))
    {
        return Err("bad Direct visual tile".into());
    }
    let mut out = Vec::with_capacity(ROWS * STREAMS * ROW);
    for (i, &id) in ids.iter().enumerate() {
        let slot = pos + i;
        let row = if let Some(span) = layout.span_at(slot) {
            image(span.emb_row + (slot - span.start))?
        } else {
            text(id)?
        };
        if row.len() != ROW {
            return Err("invalid Direct visual row size".into());
        }
        super::super::super::finite(&[&row])?;
        for _ in 0..STREAMS {
            out.extend_from_slice(&row);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::ImageSpan;

    #[test]
    fn projected_program_reuses_the_complete_target_after_its_gathers() -> Result<()> {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let plan = RowsPlan::build_ctx_capped(&spec, ROWS as u64, 1_048_576, ROWS as u64)?;
        let [model, scratch, id_lines, routes] = super::super::super::storage(&plan)?;
        for odd in [false, true] {
            let bound = Bound {
                prefill_commit: false,
                p: &plan,
                b: plan.bind(model, scratch)?,
                odd,
                id_lines,
            };
            let residual = bound.b.tensor("R0", odd)?;
            assert_eq!(residual.bytes(), (ROWS * ROW * STREAMS) as u64);
            let sequence = bound.lower(routes)?;
            let mut parts = sequence.sections(&plan)?;
            let first = &mut parts[0];
            let old = first.ops.len();
            let stock: u32 = first.ops.iter().map(Work::stock).sum();
            assert!(split_lookup(first, 4).is_err());
            let prefix = split_lookup(first, ROWS as u64)?;
            assert_eq!(prefix.len(), ROWS);
            assert!(prefix.iter().all(|op| op.wds() == 0));
            assert_eq!(first.ops.len(), old - ROWS);
            assert_eq!(first.ops.iter().map(Work::stock).sum::<u32>(), stock);
            assert_eq!(first.controls().len(), old - ROWS);
            assert!(split_lookup(first, ROWS as u64).is_err());
        }
        Ok(())
    }

    #[test]
    fn mixed_tiles_replicate_only_their_own_rows() {
        let layout = PromptLayout {
            pos3: vec![[0; 3]; 13],
            spans: vec![
                ImageSpan {
                    start: 6,
                    len: 4,
                    rows: 2,
                    cols: 2,
                    emb_row: 0,
                },
                ImageSpan {
                    start: 11,
                    len: 2,
                    rows: 1,
                    cols: 2,
                    emb_row: 4,
                },
            ],
            delta: -2,
        };
        for pos in [0, 8] {
            let ids: Vec<_> = (0..8).map(|i| (pos + i) as i32).collect();
            let out = projected(
                &layout,
                pos,
                &ids,
                |n| Ok(vec![64 + n as u8; ROW]),
                |id| Ok(vec![id as u8; ROW]),
            )
            .unwrap();
            let expected = [0, 1, 2, 3, 4, 5, 64, 65, 66, 67, 10, 68, 69, 13, 14, 15];
            assert_eq!(out.len(), ROWS * ROW * STREAMS);
            for (i, row) in out.as_chunks::<{ ROW * STREAMS }>().0.iter().enumerate() {
                assert!(row.iter().all(|&x| x == expected[pos + i]));
            }
        }
        for row in [vec![0; ROW - 1], vec![255; ROW]] {
            assert!(projected(
                &layout,
                8,
                &[0; ROWS],
                |_| Ok(row.clone()),
                |_| unreachable!()
            )
            .is_err());
        }
        assert!(projected(
            &layout,
            0,
            &[-1; ROWS],
            |_| unreachable!(),
            |_| unreachable!()
        )
        .is_err());
    }
}

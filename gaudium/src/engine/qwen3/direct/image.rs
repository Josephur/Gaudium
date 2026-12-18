//! Per-request image rows, shared by plain decode and speculative prefill.
//! No token IDs or rows of the permanent embedding table are rewritten.
use super::Result;
use crate::{
    model_spec::ModelSpec,
    vision::{
        host_vit::{HostEncodeOutcome, HostVision},
        mrope::{layout_prompt, mrope_rows, PromptLayout},
        preprocess::PreparedImage,
        VisionSpec,
    },
};
use std::ops::Range;

const ROW: usize = 5120 * 2;
pub(super) struct Images {
    pub layout: PromptLayout,
    pub content: Vec<u8>,
}
pub(super) struct Replacement {
    pub offset: u64,
    pub bytes: Range<usize>,
}

impl Images {
    pub(super) fn encode(
        host: &mut HostVision,
        model: &VisionSpec,
        ids: &[u32],
        images: &[PreparedImage],
        stopped: &(dyn Fn() -> bool + Sync),
    ) -> Result<Self> {
        let grids = images
            .iter()
            .map(|img| (img.grid_h, img.grid_w))
            .collect::<Vec<_>>();
        let layout = Self::plan(model, ids, &grids)?;
        let n = layout.image_tokens();
        host.begin_request(n)?;
        let buf = (|| -> Result<Vec<u8>> {
            for (image, span) in images.iter().zip(&layout.spans) {
                if image.n_tokens() != span.len
                    || host.encode_image(image, span.emb_row, stopped)?
                        != HostEncodeOutcome::Completed
                {
                    return Err("incomplete image encoding".into());
                }
            }
            Ok(host.embeddings_bytes_slice(0, n)?.to_vec())
        })();
        host.release_request_embeddings();
        Self::verified(layout, buf?)
    }
    // TODO(rusty-bends-overhaul): the prompt's complete ordered pad runs
    // and patch grids account for the exact rows of the projected images.
    pub(super) fn plan(
        model: &VisionSpec,
        ids: &[u32],
        grids: &[(usize, usize)],
    ) -> Result<PromptLayout> {
        if ids.is_empty()
            || ids.len() > super::LONG as usize
            || model.out_hidden != 5120
            || model.merge != 2
            || grids.is_empty()
            || grids.len() > ids.len()
            || grids
                .iter()
                .any(|&(a, b)| !matches!(a.checked_mul(b), Some(1..=16384)))
            || ids.iter().any(|&v| v >= 248320)
        {
            return Err("unsupported image geometry".into());
        }
        let ids: Vec<_> = ids.iter().map(|&v| v as i32).collect();
        let layout = layout_prompt(&ids, grids, model)?;
        if layout.delta > 0 || layout.position(ids.len(), 0) < 0 {
            return Err("invalid image position".into());
        }
        Ok(layout)
    }
    pub(super) fn verified(layout: PromptLayout, content: Vec<u8>) -> Result<Self> {
        if layout.image_tokens().checked_mul(ROW) != Some(content.len())
            || content
                .chunks_exact(2)
                .any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80)
        {
            return Err("bad projected image length or nonfinite value".into());
        }
        Ok(Self { layout, content })
    }
    // TODO(rusty-bends-overhaul): only the intersection with this launch is
    // replaced, and no source or destination range can reach an adjacent row.
    pub(super) fn overlap(&self, pos: u32, t: u32, limit: u64) -> Result<Vec<Replacement>> {
        if !matches!(t, 1 | 8 | 16 | 64 | 128 | 256)
            || u64::from(pos) + u64::from(t) > limit
            || !super::supported_context(limit)
        {
            return Err("invalid visual step".into());
        }
        let mut result = Vec::new();
        let first = pos as usize;
        let end = first + t as usize;
        for span in &self.layout.spans {
            let lo = first.max(span.start);
            let hi = end.min(span.end());
            if lo >= hi {
                continue;
            }
            let begin = (span.emb_row + (lo - span.start)) * ROW;
            let bytes = begin..begin + (hi - lo) * ROW;
            if bytes.end > self.content.len() {
                return Err("image rows outside projection".into());
            }
            result.push(Replacement {
                offset: ((lo - first) * ROW) as u64,
                bytes,
            })
        }
        Ok(result)
    }
}
// Rebuild the full pair when entering or leaving an image request. This
// also restores the text suffix after a shorter request or cancellation.
pub(super) fn positions(
    s: &ModelSpec,
    vs: &VisionSpec,
    images: Option<&Images>,
    limit: u64,
) -> Result<(Vec<u8>, Vec<u8>)> {
    if !super::supported_context(limit)
        || s.rotary_dim != 64
        || s.head_dim != 256
        || vs.mrope_section.iter().sum::<u64>() != s.rotary_dim / 2
    {
        return Err("unqualified rotary layout".into());
    }
    Ok(mrope_rows(
        s.rope_theta,
        s.rotary_dim as usize,
        vs.mrope_section,
        0,
        limit as usize,
        |slot, section| images.map_or(slot as i64, |v| v.layout.position(slot, section)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vision::mrope::ImageSpan;
    fn small() -> PromptLayout {
        PromptLayout {
            pos3: vec![[0; 3]; 23],
            spans: vec![
                ImageSpan {
                    start: 3,
                    len: 6,
                    rows: 3,
                    cols: 2,
                    emb_row: 0,
                },
                ImageSpan {
                    start: 11,
                    len: 9,
                    rows: 3,
                    cols: 3,
                    emb_row: 6,
                },
            ],
            delta: -9,
        }
    }
    #[test]
    fn image_rows_are_replaced_at_every_step_boundary() {
        let v = Images::verified(small(), vec![0; ROW * 15]).unwrap();
        for t in [1, 8, 16] {
            for pos in 0..32 {
                let mut tags = [None; 16];
                for r in v.overlap(pos, t, 4096).unwrap() {
                    assert_eq!(r.offset as usize % ROW, 0);
                    for (k, i) in (r.bytes.start / ROW..r.bytes.end / ROW).enumerate() {
                        let dst = k + r.offset as usize / ROW;
                        assert!(dst < t as usize && tags[dst].replace(i).is_none());
                    }
                }
                for j in 0..t {
                    let i = (pos + j) as usize;
                    assert_eq!(
                        tags[j as usize],
                        match i {
                            3..=8 => Some(i - 3),
                            11..=19 => Some(i - 5),
                            _ => None,
                        }
                    );
                }
            }
        }
        assert!(v.overlap(4090, 8, 4096).is_err());
        assert!(v.overlap(0, 4, 4096).is_err());
    }
    #[test]
    fn reject_short_and_nonfinite_inputs() {
        let mut b = vec![0; ROW * 15];
        b[0] = 0x80;
        b[1] = 0x7f;
        assert!(Images::verified(small(), b).is_err());
        assert!(Images::verified(small(), vec![0; ROW * 15 - 2]).is_err());
    }
}

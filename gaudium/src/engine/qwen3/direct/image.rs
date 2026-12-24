//! Per-request image rows, shared by plain decode and speculative prefill.
//! No token IDs or rows of the permanent embedding table are rewritten.
use super::Result;
use crate::{
    model_spec::ModelSpec,
    engine::{
        direct_vit::qwen_vl::{Encoder, Fault},
        qwen3::prefix_cache::{image_ids, ImageId},
    },
    vision::{
        kept::KeptImages,
        mrope::{layout_prompt, mrope_section_of, PromptLayout},
        preprocess::PreparedImage,
        VisionSpec,
    },
};
use g2cf_exec::runtime::dag::DagSession;
use std::ops::Range;

pub(super) struct Images {
    pub layout: PromptLayout,
    /// The rows of every image token: its embedding, then what is added behind each of the first
    /// layers (`VisionSpec::deepstack`).
    pub content: Vec<Vec<u8>>,
    /// Bytes of one of those rows.
    pub row: usize,
    /// The images as the prompt reuse table compares them.
    pub ids: Vec<ImageId>,
}
pub(super) struct Replacement {
    pub offset: u64,
    pub bytes: Range<usize>,
}

impl Images {
    pub(super) fn encode(
        encoder: &mut Encoder,
        kept: &mut KeptImages,
        session: &mut DagSession,
        model: &VisionSpec,
        ids: &[u32],
        images: Vec<PreparedImage>,
        [vocab, limit]: [u64; 2],
        stopped: &(dyn Fn() -> bool + Sync),
    ) -> std::result::Result<Self, Fault> {
        let grids = images
            .iter()
            .map(|img| (img.grid_h, img.grid_w))
            .collect::<Vec<_>>();
        let layout = Self::plan(model, ids, &grids, [vocab, limit]).map_err(|e| e.to_string())?;
        if images.iter().zip(&layout.spans).any(|(image, span)| image.n_tokens() != span.len) {
            return Err(Fault::Request("incomplete image encoding".into()));
        }
        let ids = image_ids(&images, &layout);
        let (rows, _) = kept.rows(images, |missing| encoder.encode(session, missing, stopped))?;
        // The spans follow the images in order, so their rows are consecutive.
        let rows: Vec<&[u16]> = rows.iter().map(|(_, rows)| rows.as_slice()).collect();
        let done = Self::verified(layout, parts(&rows, model), 2 * model.out_hidden as usize).map_err(|e| Fault::Request(e.to_string()))?;
        Ok(Self { ids, ..done })
    }
    // TODO(rusty-bends-overhaul): the prompt's complete ordered pad runs
    // and patch grids account for the exact rows of the projected images, inside the context of
    // `limit` positions. The tower projects to the language model's rows of `row` bytes, and every
    // id is inside its `vocab`.
    pub(super) fn plan(
        model: &VisionSpec,
        ids: &[u32],
        grids: &[(usize, usize)],
        [vocab, limit]: [u64; 2],
    ) -> Result<PromptLayout> {
        if ids.is_empty()
            || ids.len() as u64 > limit
            || model.merge != 2
            || grids.is_empty()
            || grids.len() > ids.len()
            || grids
                .iter()
                .any(|&(a, b)| !matches!(a.checked_mul(b), Some(1..=16384)))
            || ids.iter().any(|&v| u64::from(v) >= vocab)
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
    pub(super) fn verified(layout: PromptLayout, content: Vec<Vec<u8>>, row: usize) -> Result<Self> {
        let whole = |part: &Vec<u8>| {
            layout.image_tokens().checked_mul(row) == Some(part.len())
                && !part.chunks_exact(2).any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80)
        };
        if content.is_empty() || !content.iter().all(whole) {
            return Err("bad projected image length or nonfinite value".into());
        }
        Ok(Self { layout, content, row, ids: Vec::new() })
    }
    /// Whether `rows` of the prompt hold a row of an image.
    pub(super) fn within(&self, rows: Range<usize>) -> bool {
        self.layout.spans.iter().any(|s| s.start < rows.end && rows.start < s.end())
    }
    // TODO(rusty-bends-overhaul): only the intersection with this launch is
    // replaced, and no source or destination range can reach an adjacent row.
    pub(super) fn overlap(&self, pos: u32, t: u32, limit: u64) -> Result<Vec<Replacement>> {
        if !matches!(t, 1 | 8 | 16 | 64 | 128 | 256 | 512)
            || u64::from(pos) + u64::from(t) > limit
            || !super::whole_pages(limit)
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
            let begin = (span.emb_row + (lo - span.start)) * self.row;
            let bytes = begin..begin + (hi - lo) * self.row;
            if self.content.iter().any(|part| bytes.end > part.len()) {
                return Err("image rows outside projection".into());
            }
            result.push(Replacement {
                offset: ((lo - first) * self.row) as u64,
                bytes,
            })
        }
        Ok(result)
    }
}
/// The token rows `rows` of consecutive images, one part of every row behind the other.
// TODO(rusty-bends-overhaul): part `p` of token `t` is values `p * hidden..` of the encoder's row `t`.
fn parts(rows: &[&[u16]], model: &VisionSpec) -> Vec<Vec<u8>> {
    let (hidden, all) = (model.out_hidden as usize, 1 + model.deepstack.len());
    (0..all)
        .map(|p| {
            let tokens = rows.iter().flat_map(|image| image.chunks_exact(all * hidden));
            tokens.flat_map(|token| &token[p * hidden..][..hidden]).flat_map(|v| v.to_le_bytes()).collect()
        })
        .collect()
}
// Rebuild the full pair when entering or leaving an image request, or when a
// request takes the other form of positions than the tables hold. This also
// restores the text suffix after a shorter request or cancellation.
/// Rows `rows` of a request's `rope_c` / `rope_s` pair in a context of `limit` positions: `rope`
/// is the form its positions take (`RopePlan::rope`: the model's own, or the extension of its
/// card past the trained context, with the attention factor applied to cos and sin); `images`
/// places their M-RoPE positions with the tower's `sections`. A text request's rows are every
/// slot at its own number, as the load's are.
pub(super) fn positions(
    s: &ModelSpec,
    rope: &crate::engine::rope::Rope,
    sections: Option<[u64; 3]>,
    images: Option<&Images>,
    rows: Range<usize>,
    limit: u64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if !super::whole_pages(limit)
        || rows.start > rows.end
        || rows.end as u64 > limit
        || !(1..=128).contains(&s.rotary_dim)
        || s.rotary_dim > s.head_dim
        || rope.inv.len() as u64 != s.rotary_dim / 2
        || sections.is_some_and(|v| v.iter().sum::<u64>() != s.rotary_dim / 2)
        || (images.is_some() && sections.is_none())
    {
        return Err("unqualified rotary layout".into());
    }
    // (uploaded in place through `row_bytes`: a million rows are a GiB, too much to copy)
    Ok(match (images, sections) {
        (Some(v), Some(sections)) => rope.rows(
            rows.start,
            rows.end,
            |pair| mrope_section_of(pair, sections),
            |slot, section| v.layout.position(slot, section),
        ),
        _ => rope.rows(rows.start, rows.end, |_| 0, |slot, _| slot as i64),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROW: usize = 5120 * 2;

    /// Images whose tokens have the embedding alone.
    fn verified(layout: PromptLayout, content: Vec<u8>) -> Result<Images> {
        Images::verified(layout, vec![content], ROW)
    }

    #[test]
    fn a_tokens_parts_stay_with_their_token() {
        let mut vs = crate::vision::test_util::qwen38_vision_spec();
        (vs.out_hidden, vs.deepstack) = (2, vec![3, 5]);
        // token t of an image holds 10 t + part, twice
        let image = |from: u16, n: u16| (from..from + n).flat_map(|t| [0, 1, 2].map(|p| [10 * t + p; 2])).flatten().collect::<Vec<u16>>();
        let got = parts(&[&image(1, 2), &image(3, 1)], &vs);
        let want = [0u16, 1, 2].map(|p| [1u16, 2, 3].iter().flat_map(|t| [10 * t + p; 2]).flat_map(u16::to_le_bytes).collect::<Vec<u8>>());
        assert_eq!(got, want);
    }

    /// Qwen3.8 27B as its checkpoint states it: 262,144 positions, which its card extends with
    /// YaRN (factor 4).
    fn bytes(v: &[f32]) -> Vec<u8> {
        crate::engine::rope::row_bytes(v).into_owned()
    }

    fn qwen38() -> (ModelSpec, crate::engine::rope::RopePlan) {
        let mut s = ModelSpec::from_config_json(crate::vision::test_util::QWEN38_27B_CONFIG).unwrap();
        s.stated_ctx = Some(262_144);
        let plan = crate::engine::rope::RopePlan::new(&s.rope_facts(), Default::default()).unwrap();
        (s, plan)
    }

    #[test]
    fn a_native_text_request_gets_the_tables_the_load_uploads() {
        use crate::engine::rope::Positions;
        let (s, plan) = qwen38();
        assert_eq!(plan.limit, Some(1_048_576));
        let load = crate::engine::packer::rope_tables(&s.own_rope(), 4096);
        for sections in [None, Some([11, 11, 10])] {
            let (c, sin) = positions(&s, plan.rope(Positions::Native), sections, None, 0..4096, 4096).unwrap();
            assert_eq!((bytes(&c), bytes(&sin)), load);
        }
        // the old image path's rows for text positions are the same rows
        let old = crate::vision::mrope::mrope_rows(s.rope_theta, s.rotary_dim as usize, [11, 11, 10], 0, 4096, |slot, _| slot as i64);
        assert_eq!(old, load);
    }

    #[test]
    fn an_extended_request_gets_the_yarn_rows_with_their_attention_factor() {
        use crate::engine::rope::Positions;
        let (s, plan) = qwen38();
        let (native, _) = positions(&s, plan.rope(Positions::Native), None, None, 0..4096, 4096).unwrap();
        let (long, _) = positions(&s, plan.rope(Positions::Long), None, None, 0..4096, 4096).unwrap();
        assert_ne!(native, long);
        let f = |b: &[f32], i: usize| b[i];
        // position 0: every rotated lane's cos is the attention factor 0.1 ln 4 + 1
        let m = (0.1 * 4f64.ln() + 1.0) as f32;
        assert_eq!((f(&native, 0), f(&long, 0)), (1.0, m));
        // the fastest pair keeps its frequency: at position 1 it differs only by the factor
        assert!((f(&long, 128) - m * f(&native, 128)).abs() < 1e-6);
        // the slowest pair turns four times slower
        let slow = |b: &[f32], pos: usize| f(b, pos * 128 + 64 + 15);
        assert!((slow(&long, 4) / m - slow(&native, 1)).abs() < 1e-6);
    }

    #[test]
    fn image_rows_need_the_towers_sections() {
        use crate::engine::rope::Positions;
        let (s, plan) = qwen38();
        let v = verified(small(), vec![0; ROW * 15]).unwrap();
        assert!(positions(&s, plan.rope(Positions::Native), None, Some(&v), 0..4096, 4096).is_err());
        assert!(positions(&s, plan.rope(Positions::Native), Some([11, 11, 10]), Some(&v), 0..4096, 4096).is_ok());
        assert!(positions(&s, plan.rope(Positions::Native), Some([11, 11, 11]), Some(&v), 0..4096, 4096).is_err());
        assert!(positions(&s, plan.rope(Positions::Native), None, None, 0..4096, 4096 + 1).is_err());
    }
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
        let v = verified(small(), vec![0; ROW * 15]).unwrap();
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
    fn every_prompt_tile_width_places_each_image_row_once() {
        // One image inside a 512-row tile past the first KV chunk, one that
        // crosses two tile boundaries, and one that ends the prompt.
        let spans = [(4_100, 40), (4_600, 1_100), (6_100, 44)];
        let total: usize = spans.iter().map(|s| s.1).sum();
        let mut row = 0;
        let layout = PromptLayout {
            pos3: vec![[0; 3]; 6_144],
            spans: spans
                .iter()
                .map(|&(start, len)| {
                    row += len;
                    ImageSpan {
                        start,
                        len,
                        rows: 1,
                        cols: len,
                        emb_row: row - len,
                    }
                })
                .collect(),
            delta: 0,
        };
        let v = verified(layout, vec![0; ROW * total]).unwrap();
        for t in [64usize, 128, 256, 512] {
            let mut seen = vec![None; 6_144];
            for pos in (0..6_144).step_by(t) {
                for r in v.overlap(pos as u32, t as u32, super::super::LONG).unwrap() {
                    assert_eq!((r.offset as usize % ROW, r.bytes.len() % ROW), (0, 0));
                    assert!(r.offset as usize + r.bytes.len() <= t * ROW);
                    for (k, i) in (r.bytes.start / ROW..r.bytes.end / ROW).enumerate() {
                        let at = pos + r.offset as usize / ROW + k;
                        assert!(seen[at].replace(i).is_none(), "T{t} row {at}");
                    }
                }
            }
            let mut next = 0;
            for (at, got) in seen.iter().enumerate() {
                let inside = spans.iter().any(|&(s, n)| (s..s + n).contains(&at));
                assert_eq!(*got, inside.then_some(next), "T{t} row {at}");
                next += usize::from(inside);
            }
            assert_eq!(next, total);
        }
    }
    #[test]
    fn the_projected_rows_have_the_language_models_width_and_ids() {
        // Qwen3.8 27B (5,120 values a row) and Qwen3.6 35B-A3B (2,048).
        for (hidden, vocab) in [(5120u64, 248_320u64), (2048, 248_320), (2048, 151_936)] {
            let mut v = crate::vision::test_util::qwen38_vision_spec();
            // (a pad token inside the smaller vocabulary)
            (v.out_hidden, v.image_token_id) = (hidden, 151_655);
            let pad = 151_655;
            let plan = |ids: &[u32]| Images::plan(&v, ids, &[(4, 6)], [vocab, 4096]);
            let layout = plan(&[1, 2, pad, pad, pad, pad, pad, pad, 3]).unwrap();
            assert!(plan(&[1, vocab as u32, pad, pad, pad, pad, pad, pad, 3]).is_err());
            let row = hidden as usize * 2;
            assert!(Images::verified(layout.clone(), vec![vec![0; row * 5]], row).is_err());
            let im = Images::verified(layout, vec![vec![0; row * 6]], row).unwrap();
            let put = im.overlap(4, 8, 4096).unwrap();
            assert_eq!(put.len(), 1);
            assert_eq!((put[0].offset, put[0].bytes.clone()), (0, 2 * row..6 * row));
        }
    }
    #[test]
    fn reject_short_and_nonfinite_inputs() {
        let mut b = vec![0; ROW * 15];
        b[0] = 0x80;
        b[1] = 0x7f;
        assert!(verified(small(), b).is_err());
        let v = verified(small(), vec![0; ROW * 15]).unwrap();
        let inside = [(0, 3), (3, 4), (8, 9), (9, 11), (10, 12), (20, 99)].map(|(a, b)| v.within(a..b));
        assert_eq!(inside, [false, true, true, false, true, false]);
        assert!(verified(small(), vec![0; ROW * 15 - 2]).is_err());
    }
}

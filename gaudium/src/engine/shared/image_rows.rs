//! Per-request image rows, shared by plain decode and speculative prefill.
//! No token IDs or rows of the permanent embedding table are rewritten.
use crate::engine::shared::direct_context::direct_context_pages as whole_pages;
use crate::engine::shared::lease::Lease;
use crate::{
    logit_row::as_bytes,
    model_spec::ModelSpec,
    engine::{
        direct_image::ImageLimits,
        direct_lanes::Refused,
        direct_vit::{qwen_vl::{Encoder, QwenVision}, room::{Loan, Room}},
        lane_media::{Fault, LaneImages, LaneInputs},
        shared::prefix_cache::{image_ids, ImageId},
        EngineConfig,
    },
    vision::{
        kept::KeptImages,
        mrope::{layout_prompt, mrope_section_of, PromptLayout},
        preprocess::PreparedImage,
        VisionReport, VisionSpec,
    },
};
use g2cf_exec::runtime::dag::DagSession;
use std::{borrow::Cow, ops::Range, sync::Arc};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone)]
pub(in crate::engine) struct Images {
    pub layout: Arc<PromptLayout>,
    /// The encoder's rows of each image, once it has run. A row is its token's embedding, then what is
    /// added behind each of the first layers (`VisionSpec::deepstack`).
    rows: Vec<Option<Arc<Vec<u16>>>>,
    /// The parts of a row, and the values of each.
    parts: usize,
    width: usize,
    /// The images as the prompt reuse table compares them.
    pub ids: Vec<ImageId>,
    /// How many of them had their rows from the request before.
    pub reused: usize,
}
/// Rows of a tile that rows of an image take the place of.
pub(in crate::engine) struct Replacement {
    /// The first of them in the tile.
    pub at: usize,
    image: usize,
    pub rows: Range<usize>,
}

impl Images {
    pub(in crate::engine) fn encode(
        encoder: &mut Encoder,
        kept: &mut KeptImages,
        session: &mut DagSession,
        loan: Option<&Loan<'_>>,
        model: &VisionSpec,
        ids: &[u32],
        images: Vec<PreparedImage>,
        limits: [u64; 2],
        stopped: &(dyn Fn() -> bool + Sync),
    ) -> std::result::Result<Self, Fault> {
        let mut all = Self::waiting(model, ids, &images, limits).map_err(|e| e.to_string())?;
        let (encoded, reused) = kept.rows(images, |missing| encoder.encode(session, loan, missing, stopped))?;
        all.reused = reused;
        for (i, (_, rows)) in encoded.iter().enumerate() {
            all.fill(i, rows).map_err(|e| Fault::Request(e.to_string()))?;
        }
        Ok(all)
    }

    /// The images of a prompt in their places, none encoded yet ([`Images::plan`]).
    pub(in crate::engine) fn waiting<'a>(model: &VisionSpec, ids: &[u32], images: impl IntoIterator<Item = &'a PreparedImage>, limits: [u64; 2]) -> Result<Self> {
        let images: Vec<_> = images.into_iter().collect();
        let grids = images.iter().map(|img| (img.grid_h, img.grid_w)).collect::<Vec<_>>();
        let layout = Self::plan(model, ids, &grids, limits)?;
        if images.iter().zip(&layout.spans).any(|(image, span)| image.n_tokens() != span.len) {
            return Err("incomplete image encoding".into());
        }
        Ok(Self { ids: image_ids(images, &layout), ..Self::placed(layout, [1 + model.deepstack.len(), model.out_hidden as usize]) })
    }

    /// Images at `layout` whose rows have `parts` parts of `width` values.
    pub(in crate::engine) fn placed(layout: PromptLayout, [parts, width]: [usize; 2]) -> Self {
        Self { rows: vec![None; layout.spans.len()], layout: Arc::new(layout), parts, width, ids: Vec::new(), reused: 0 }
    }

    /// Takes the encoder's rows of image `i`, if it has none yet.
    // TODO(rusty-bends-overhaul): an image that has rows has all of its span's, and each is finite.
    pub(in crate::engine) fn fill(&mut self, i: usize, rows: &Arc<Vec<u16>>) -> Result<()> {
        let to = self.rows.get_mut(i).ok_or("rows of an image the prompt does not have")?;
        if to.is_none() {
            let whole = self.layout.spans[i].len * self.parts * self.width;
            if rows.len() != whole || rows.iter().any(|v| v & 0x7f80 == 0x7f80) {
                return Err("bad projected image length or nonfinite value".into());
            }
            *to = Some(rows.clone());
        }
        Ok(())
    }

    /// Bytes of one part of a row.
    pub(in crate::engine) fn row_bytes(&self) -> usize {
        2 * self.width
    }

    /// The layers behind which something is added ([`Self::part`] 1 and up).
    pub(in crate::engine) fn deep(&self) -> usize {
        self.parts - 1
    }

    /// Part `part` of the rows that `r` puts in a tile.
    // TODO(rusty-bends-overhaul): part `p` of token `t` is values `p * width..` of the encoder's row `t`.
    pub(in crate::engine) fn part(&self, r: &Replacement, part: usize) -> Result<Cow<'_, [u8]>> {
        if part >= self.parts {
            return Err("missing DeepStack rows".into());
        }
        let rows = self.rows.get(r.image).and_then(Option::as_ref).ok_or("a tile of an image that is not encoded")?;
        let row = self.parts * self.width;
        let rows = rows.get(r.rows.start * row..r.rows.end * row).ok_or("image rows outside projection")?;
        Ok(match self.parts {
            1 => Cow::Borrowed(as_bytes(rows)),
            _ => Cow::Owned(rows.chunks_exact(row).flat_map(|token| as_bytes(&token[part * self.width..][..self.width])).copied().collect()),
        })
    }

    // TODO(rusty-bends-overhaul): the prompt's complete ordered pad runs
    // and patch grids account for the exact rows of the projected images, inside the context of
    // `limit` positions. The tower projects to the language model's rows of `row` bytes, and every
    // id is inside its `vocab`. How large an image may be is the load's to say: its link and its
    // encoder have held each against the patches it is planned for (`ImageLimits`).
    pub(in crate::engine) fn plan(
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
                .any(|&(a, b)| !matches!(a.checked_mul(b), Some(1..)))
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
    /// Whether `rows` of the prompt hold a row of an image.
    pub(in crate::engine) fn within(&self, rows: Range<usize>) -> bool {
        self.layout.spans.iter().any(|s| s.start < rows.end && rows.start < s.end())
    }
    // TODO(rusty-bends-overhaul): only the intersection with this launch is
    // replaced, and no source or destination range can reach an adjacent row.
    pub(in crate::engine) fn overlap(&self, pos: u32, t: u32, limit: u64) -> Result<Vec<Replacement>> {
        if t == 0
            || u64::from(pos) + u64::from(t) > limit
            || !whole_pages(limit)
        {
            return Err("invalid visual step".into());
        }
        let mut result = Vec::new();
        let first = pos as usize;
        let end = first + t as usize;
        for (image, span) in self.layout.spans.iter().enumerate() {
            let (lo, hi) = (first.max(span.start), end.min(span.end()));
            if lo < hi {
                result.push(Replacement { at: lo - first, image, rows: lo - span.start..hi - span.start });
            }
        }
        Ok(result)
    }
}
/// The images of the lanes of a load. Its encoder on the card is its engine's.
pub(in crate::engine) struct Pictures {
    pub(in crate::engine) images: LaneImages,
    /// The places of each lane's images in its prompt, with the rows encoded so far (`None`: its request
    /// has no images).
    pub(in crate::engine) placed: Vec<Option<Images>>,
}

impl Pictures {
    /// `name`: the engine's, for what a request is told.
    pub(in crate::engine) fn new(name: &'static str, cfg: &EngineConfig, spec: &VisionSpec, inputs: LaneInputs<PreparedImage>) -> Self {
        let images = LaneImages::new(spec.clone(), ImageLimits::new(name, cfg, Some(spec)), inputs);
        Self { images, placed: (0..cfg.lanes).map(|_| None).collect() }
    }

    /// The request of lane `lane` with this `prompt` begins, inside `limits` ([`Images::plan`]), with
    /// the images the lane was brought.
    // TODO(rusty-bends-overhaul): a request without images leaves none of an earlier one in place.
    pub(in crate::engine) fn begin(&mut self, lane: usize, prompt: &[u32], limits: [u64; 2]) -> Result<()> {
        self.placed[lane] = None;
        let (spec, mut placed) = (&self.images.spec, None);
        self.images.inputs.begin(lane, prompt, |images| -> Result<_> {
            if images.is_empty() {
                return Ok(vec![]);
            }
            let all = Images::waiting(spec, prompt, images.iter().map(|im| &**im), limits)?;
            let runs = all.layout.spans.iter().map(|s| (s.start, s.len)).collect();
            placed = Some(all);
            Ok(runs)
        })?;
        self.placed[lane] = placed;
        self.fill(lane)
    }

    /// See [`LaneInputs::prepare`].
    pub(in crate::engine) fn prepare(&mut self, lane: usize, at: Range<usize>, card: impl FnMut(&[Arc<PreparedImage>]) -> std::result::Result<Vec<Vec<u16>>, Fault>) -> Result<bool> {
        let ends = self.images.inputs.prepare(lane, at, card).map_err(Fault::of_lane)?;
        self.fill(lane)?;
        Ok(ends)
    }

    /// [`Self::prepare`] with the encoder on the card, if the load has it there. `room`: the workspace of
    /// the lanes' steps, where it works in that one. It is asked for only when there is an image to encode.
    pub(in crate::engine) fn encode(&mut self, lane: usize, at: Range<usize>, session: &mut DagSession, lease: &Lease, card: Option<&QwenVision>, mut room: Option<&mut Room>) -> Result<bool> {
        self.prepare(lane, at, |images| {
            lease.before_program().map_err(|e| Fault::Device(e.to_string()))?;
            let loan = room.as_deref_mut().map(Room::between).transpose().map_err(|e| Fault::Device(e.to_string()))?;
            card.ok_or_else(|| Fault::Device("no encoder on the card".into()))?.first(session, loan.as_ref(), images)
        })
    }

    /// Puts what is encoded of lane `lane`'s images in its places.
    fn fill(&mut self, lane: usize) -> Result<()> {
        let Some(all) = &mut self.placed[lane] else { return Ok(()) };
        for (i, (_, _, rows)) in self.images.inputs.lane(lane).placed().enumerate() {
            rows.map_or(Ok(()), |rows| all.fill(i, rows)).map_err(|e| Refused(e.to_string()))?;
        }
        Ok(())
    }

    /// Lane `lane`'s request ended: its images keep their places, not their rows.
    pub(in crate::engine) fn ended(&mut self, lane: usize) {
        if let Some(all) = self.placed.get_mut(lane).and_then(Option::as_mut) {
            all.rows.fill(None);
        }
        self.images.inputs.forget(lane);
    }

    /// Every lane's request ended.
    pub(in crate::engine) fn cleared(&mut self) {
        (0..self.placed.len()).for_each(|lane| self.ended(lane));
    }

    pub(in crate::engine) fn report(&self, lane: usize) -> Option<VisionReport> {
        let rope_delta = self.placed.get(lane)?.as_ref().map_or(0, |v| v.layout.delta);
        self.images.inputs.lane(lane).report().map(|r| VisionReport { rope_delta, ..r })
    }
}

// Rebuild the full pair when entering or leaving an image request, or when a
// request takes the other form of positions than the tables hold. This also
// restores the text suffix after a shorter request or cancellation.
/// Rows `rows` of a request's `rope_c` / `rope_s` pair in a context of `limit` positions: `rope`
/// is the form its positions take (`RopePlan::rope`: the model's own, or the extension of its
/// card past the trained context, with the attention factor applied to cos and sin); `images`
/// places their M-RoPE positions with the tower's `sections`. A text request's rows are every
/// slot at its own number, as the load's are.
pub(in crate::engine) fn positions(
    s: &ModelSpec,
    rope: &crate::engine::rope::Rope,
    sections: Option<[u64; 3]>,
    images: Option<&Images>,
    rows: Range<usize>,
    limit: u64,
) -> Result<(Vec<f32>, Vec<f32>)> {
    if !whole_pages(limit)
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
    }?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WIDTH: usize = 5120;

    /// Images whose tokens have the embedding alone: the number of the token among those of all images.
    fn encoded(layout: PromptLayout) -> Images {
        let mut v = Images::placed(layout, [1, WIDTH]);
        for (i, span) in v.layout.spans.clone().iter().enumerate() {
            let rows = (span.emb_row..span.emb_row + span.len).flat_map(|t| vec![t as u16; WIDTH]).collect();
            v.fill(i, &Arc::new(rows)).unwrap();
        }
        v
    }

    /// The numbers of the tokens that `r` puts in a tile, which hold nothing else.
    fn tokens(v: &Images, r: &Replacement) -> Vec<usize> {
        let bytes = v.part(r, 0).unwrap();
        assert_eq!(bytes.len(), r.rows.len() * v.row_bytes());
        let token = |row: &[u8]| {
            assert!(row.chunks_exact(2).all(|b| b == &row[..2]));
            usize::from(u16::from_le_bytes([row[0], row[1]]))
        };
        bytes.chunks_exact(v.row_bytes()).map(token).collect()
    }

    #[test]
    fn a_tokens_parts_stay_with_their_token() {
        let span = |start, len, emb_row| ImageSpan { start, len, rows: 1, cols: len, emb_row };
        let layout = PromptLayout { pos3: vec![[0; 3]; 9], spans: vec![span(1, 2, 0), span(5, 1, 2)], delta: 0 };
        let mut v = Images::placed(layout, [3, 2]);
        // token t of an image holds 10 t + part, twice
        let image = |from: u16, n: u16| Arc::new((from..from + n).flat_map(|t| [0, 1, 2].map(|p| [10 * t + p; 2])).flatten().collect::<Vec<u16>>());
        v.fill(0, &image(1, 2)).unwrap();
        let of = |v: &Images, part: usize| -> Result<Vec<u8>> {
            Ok(v.overlap(0, 8, 4096)?.iter().map(|r| v.part(r, part).map(Cow::into_owned)).collect::<Result<Vec<_>>>()?.concat())
        };
        assert!(of(&v, 0).is_err(), "the second image is not encoded");
        v.fill(1, &image(3, 1)).unwrap();
        // (what an image has it keeps)
        v.fill(0, &image(7, 2)).unwrap();
        for p in 0..3 {
            let want: Vec<u8> = [1u16, 2, 3].iter().flat_map(|t| [10 * t + p; 2]).flat_map(u16::to_le_bytes).collect();
            assert_eq!(of(&v, p.into()).unwrap(), want);
        }
        assert!(of(&v, 3).is_err() && v.fill(2, &image(1, 1)).is_err());
    }

    /// Qwen3.8 27B as its checkpoint states it: 262,144 positions, which its card extends with
    /// YaRN (factor 4).
    fn table(v: &[f32]) -> Vec<u8> {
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
        let load = crate::engine::packer::rope_tables(&s.own_rope(), 4096).unwrap();
        for sections in [None, Some([11, 11, 10])] {
            let (c, sin) = positions(&s, plan.rope(Positions::Native), sections, None, 0..4096, 4096).unwrap();
            assert_eq!((table(&c), table(&sin)), load);
        }
        // the old image path's rows for text positions are the same rows
        let old = crate::vision::mrope::mrope_rows(s.rope_theta, s.rotary_dim as usize, [11, 11, 10], 0, 4096, |slot, _| slot as i64).unwrap();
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
        let v = Images::placed(small(), [1, WIDTH]);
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
        let v = encoded(small());
        for t in [1, 4, 8, 13, 16] {
            for pos in 0..32 {
                let mut tags = [None; 16];
                for r in v.overlap(pos, t, 4096).unwrap() {
                    for (k, i) in tokens(&v, &r).into_iter().enumerate() {
                        assert!(r.at + k < t as usize && tags[r.at + k].replace(i).is_none());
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
        assert!(v.overlap(0, 0, 4096).is_err());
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
        let v = encoded(layout);
        for t in [64usize, 128, 256, 512] {
            let mut seen = vec![None; 6_144];
            for pos in (0..6_144).step_by(t) {
                for r in v.overlap(pos as u32, t as u32, crate::engine::shared::direct_context::DIRECT_LONG_CTX).unwrap() {
                    assert!(r.at + r.rows.len() <= t);
                    for (k, i) in tokens(&v, &r).into_iter().enumerate() {
                        let at = pos + r.at + k;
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
            let width = hidden as usize;
            let mut im = Images::placed(layout, [1, width]);
            assert!(im.fill(0, &Arc::new(vec![0; width * 5])).is_err());
            im.fill(0, &Arc::new(vec![0; width * 6])).unwrap();
            let put = im.overlap(4, 8, 4096).unwrap();
            assert_eq!(put.len(), 1);
            assert_eq!((put[0].at, put[0].rows.clone(), im.part(&put[0], 0).unwrap().len()), (0, 2..6, 4 * 2 * width));
        }
    }
    /// An encoder on the processor takes images past the towers of a card (2,304 x 2,304 pixels have
    /// 20,736 patches): the bounds are the load's own patches and its context.
    #[test]
    fn an_image_is_as_large_as_its_load_allows() {
        use crate::engine::direct_image::tests as pictures;
        let v = crate::vision::test_util::qwen38_vision_spec();
        let of = |tokens: u64, ctx: u64| {
            let mut cfg = pictures::cfg(&v, tokens, 16_384);
            cfg.max_ctx = ctx;
            ImageLimits::new("Test", &cfg, Some(&v))
        };
        let image = pictures::image(&v, (72, 72), 0);
        assert_eq!((image.width, image.height, image.n_patches()), (2_304, 2_304, 20_736));
        let images = [image];
        of(16_384, 32_768).validate(Some(&v), &images).unwrap();
        assert!(of(4_096, 32_768).validate(Some(&v), &images).unwrap_err().contains("20736 patches exceeds the 16384"));
        assert!(of(16_384, 4_096).validate(Some(&v), &images).is_err());
        let ids: Vec<u32> = [vec![1], vec![v.image_token_id as u32; 72 * 72], vec![2]].concat();
        let vocab = v.image_token_id as u64 + 1;
        let placed = Images::waiting(&v, &ids, &images, [vocab, 32_768]).unwrap();
        assert_eq!(placed.layout.spans.iter().map(|s| (s.start, s.len)).collect::<Vec<_>>(), [(1, 5_184)]);
        assert!(Images::waiting(&v, &ids, &images, [vocab, 4_096]).is_err());
    }
    #[test]
    fn reject_short_and_nonfinite_inputs() {
        let mut v = Images::placed(small(), [1, WIDTH]);
        let mut rows = vec![0; WIDTH * 6];
        rows[0] = 0x7f80;
        assert!(v.fill(0, &Arc::new(rows.clone())).is_err());
        rows[0] = 0x7f7f;
        assert!(v.fill(0, &Arc::new(rows[1..].to_vec())).is_err());
        v.fill(0, &Arc::new(rows)).unwrap();
        let inside = [(0, 3), (3, 4), (8, 9), (9, 11), (10, 12), (20, 99)].map(|(a, b)| v.within(a..b));
        assert_eq!(inside, [false, true, true, false, true, false]);
    }
}

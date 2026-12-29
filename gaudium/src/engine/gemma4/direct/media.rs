//! The images and audio clips of the requests of a Gemma 4 load's lanes ([`super::batch`]).
//!
//! Both are encoded on the card, one run of it between two turns of the lanes ([`crate::engine::lane_media`]). A
//! video is images in a row, and a request may mix all three: they take their rows in the order its
//! prompt names them.
use super::image::Placed;
use super::plan::TILE;
use super::runtime::Resident;
use super::worker::{in_order, spans};
use crate::engine::direct_audio::{clip_ids, AudioInput, Clip};
use crate::engine::direct_batch_worker::Reply;
use crate::engine::direct_image::{image_ids, ImageLimits};
use crate::engine::direct_lanes::Refused;
use crate::engine::gemma4::audio::{paired_runs, MediaKind, MediaRun};
use crate::engine::lane_media::{admit, Fault, Input, LaneEncoder, LaneImages, LaneInputs, LaneMedia, Rows, Waiting};
use crate::engine::shared::prefix_cache::ImageId;
use crate::engine::shared::lease::Lease;
use crate::engine::EngineConfig;
use crate::vision::VisionSpec;
use std::{ops::Range, sync::Arc};

pub(super) struct Media {
    pub(super) images: LaneImages,
    pub(super) audio: Option<(AudioInput, LaneInputs<Clip>)>,
    /// Whether the rows of an image attend each other both ways ([`crate::engine::gemma4::G4Dims::image_blocks`]).
    both_ways: bool,
    lanes: Vec<Held>,
}

/// What the request of a lane holds besides its text.
#[derive(Default)]
struct Held {
    runs: Vec<MediaRun>,
    placed: Placed,
    /// As the table of kept prompts compares them.
    marks: Vec<ImageId>,
}

impl Media {
    pub(super) fn new(cfg: &EngineConfig, lanes: usize, spec: VisionSpec, audio: Option<AudioInput>, both_ways: bool) -> Self {
        let limits = ImageLimits::new("Gemma 4", cfg, Some(&spec));
        let width = spec.token_row();
        Self {
            images: LaneImages::new(spec, limits, LaneInputs::new(lanes, LaneEncoder::Card)),
            audio: audio.map(|input| (input, LaneInputs::new(lanes, LaneEncoder::Card).within(input.room(width)))),
            both_ways,
            lanes: (0..lanes).map(|_| Held::default()).collect(),
        }
    }

    /// The request of lane `lane` with this `prompt` begins, with the images and clips the lane was
    /// brought.
    // TODO(rusty-bends-overhaul): every image and clip has a run of the prompt of its own, and a request
    // leaves none of an earlier one in place, whether it is refused or not.
    pub(super) fn begin(&mut self, lane: usize, prompt: &[i32]) -> Reply<()> {
        let Self { images, audio, both_ways, lanes } = self;
        lanes[lane] = Held::default();
        let seen: Vec<u64> = images.inputs.brought(lane).iter().map(|im| im.n_tokens() as u64).collect();
        let heard: Vec<u64> = audio.iter().flat_map(|a| a.1.brought(lane)).map(|c| c.tokens as u64).collect();
        let runs = paired_runs(prompt, &images.spec.pads(), audio.as_ref().map(|a| a.0.pad), &seen, &heard);
        let at = |kind| runs.as_ref().map(|r| spans(r, kind)).map_err(String::clone);
        // (both begin whatever the runs are: what the lane was brought is this request's alone)
        let (mut seen, mut heard) = (Vec::new(), Vec::new());
        // (what is kept of an image or a clip is found again behind equal ones of both kinds)
        let sounds = audio.as_ref().zip(at(MediaKind::Audio).ok()).map_or(vec![], |(a, at)| clip_ids(a.1.brought(lane), &at));
        let sights = at(MediaKind::Image).map_or(vec![], |at| image_ids(images.inputs.brought(lane), &at));
        let looks = images.inputs.place(lane, (prompt, &sounds), |x| at(MediaKind::Image).inspect(|at| seen = image_ids(x, at)));
        let listens = audio.as_mut().map_or(Ok(()), |a| a.1.place(lane, (prompt, &sights), |x| at(MediaKind::Audio).inspect(|at| heard = clip_ids(x, at))));
        looks.and(listens)?;
        // (pictures and clips take the room of the same host)
        let mut all: Vec<&mut dyn Waiting> = vec![&mut images.inputs];
        all.extend(audio.as_mut().map(|a| &mut a.1 as &mut dyn Waiting));
        admit(lane, &mut all)?;
        let runs = runs?;
        let marks = in_order(&runs, seen, heard)?;
        let blocks = if *both_ways { spans(&runs, MediaKind::Image) } else { vec![] };
        let placed = Placed { spans: runs.iter().map(|r| (r.start, r.len)).collect(), rows: vec![None; runs.len()], blocks };
        lanes[lane] = Held { runs, placed, marks };
        Ok(())
    }

    /// Encodes the next images or the next clip that the tiles from row `from` of lane `lane`'s prompt on read,
    /// and says whether there was one ([`LaneInputs::prepare`]).
    pub(super) fn prepare(&mut self, lane: usize, from: usize, r: &mut Resident, lease: &Lease) -> std::result::Result<bool, Fault> {
        let fault = |e: Box<dyn std::error::Error + 'static>| match e.downcast::<Refused>() {
            Ok(why) => Fault::Request(why.0),
            Err(e) => Fault::Device(e.to_string()),
        };
        let eps = self.audio.as_ref().map_or(0.0, |a| a.0.dims.eps);
        let at = tiles_at(from, r.layout.ctx as usize);
        self.encode(lane, at, |next| match next {
            Next::Images(images) => r.encode_first(images, lease).map_err(fault),
            Next::Clip(c) => r.encode_clip(eps, c, lease).map(|rows| vec![rows]).map_err(fault),
        })
    }

    // TODO(rusty-bends-overhaul): behind a `false`, every image and clip with a row in `at` has its soft
    // tokens in place, each at the run it takes.
    fn encode(&mut self, lane: usize, at: Range<usize>, mut run: impl FnMut(Next<'_>) -> std::result::Result<Vec<Vec<u16>>, Fault>) -> std::result::Result<bool, Fault> {
        let Self { images, audio, lanes, .. } = self;
        let own = &mut lanes[lane];
        if own.runs.is_empty() {
            return Ok(false);
        }
        if images.inputs.prepare(lane, at.clone(), |x| run(Next::Images(x)))? {
            return Ok(true);
        }
        let mut heard = Vec::new();
        if let Some((_, clips)) = audio {
            if clips.prepare(lane, at, |x| run(Next::Clip(&x[0])))? {
                return Ok(true);
            }
            heard = soft(clips.lane(lane));
        }
        own.placed.rows = in_order(&own.runs, soft(images.inputs.lane(lane)), heard)?;
        Ok(false)
    }

    /// Lane `lane`'s request ended: what it held keeps its places, not its rows.
    pub(super) fn ended(&mut self, lane: usize) {
        let Some(own) = self.lanes.get_mut(lane) else { return };
        own.placed.rows.fill(None);
        self.images.inputs.forget(lane);
        if let Some((_, clips)) = &mut self.audio {
            clips.forget(lane);
        }
    }

    /// Where lane `lane`'s images and clips are in its prompt, with the soft tokens there are.
    pub(super) fn placed(&self, lane: usize) -> &Placed {
        &self.lanes[lane].placed
    }

    pub(super) fn marks(&self, lane: usize) -> &[ImageId] {
        &self.lanes[lane].marks
    }

    /// What the encoder did for the clips of lane `lane`'s request (`None`: it has none).
    pub(super) fn heard(&self, lane: usize) -> Option<String> {
        let clips = self.audio.as_ref()?.1.lane(lane);
        let (n, tokens) = clips.placed().fold((0, 0), |(n, tokens), (run, ..)| (n + 1, tokens + run.1));
        (n > 0).then(|| format!("{n} clips of {tokens} soft tokens, {} reused, {:.1} ms", clips.reused(), clips.encode_ms()))
    }
}

/// What the encoders of a load run for.
enum Next<'a> {
    /// The first of these, as many as share a run.
    Images(&'a [Arc<crate::vision::PreparedImage>]),
    Clip(&'a Clip),
}

/// The rows of a prompt that a submission from row `from` on may read, in a load of `ctx` positions: two
/// tiles, and the last one of a full context starts early ([`crate::engine::direct_prompt::Tail::Shift`]).
fn tiles_at(from: usize, ctx: usize) -> Range<usize> {
    let tile = TILE as usize;
    from.min(ctx.saturating_sub(tile))..from + 2 * tile
}

/// The soft tokens of a request's images, or of its clips, those that have some.
fn soft<T: Input>(of: &LaneMedia<T>) -> Vec<Option<Rows>> {
    of.placed().map(|(.., rows)| rows.cloned()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_audio::tests::{clip, input};
    use crate::engine::direct_image::tests::{cfg, image};
    use crate::engine::gemma4::vision::G4vKind;

    /// Two lanes of a load of 4096 positions, and the token of an image's rows.
    fn media(both_ways: bool) -> (Media, i32) {
        let spec = super::super::tests::geo(G4vKind::Unified, 280).spec;
        let pad = spec.pads()[0];
        (Media::new(&cfg(&spec, 2520, 1120), 2, spec, Some(input(16)), both_ways), pad)
    }

    /// Encodes all that rows `at` of the lane's prompt need, one image a run. The rows of an input are its
    /// first value, and so is what comes back for each that was encoded.
    fn encoded(m: &mut Media, lane: usize, at: Range<usize>) -> Vec<u16> {
        let mut ran = Vec::new();
        let mut run = |next: Next<'_>| {
            let value = match next {
                Next::Images(images) => images[0].pixels[0],
                Next::Clip(c) => c.values[0],
            };
            ran.push(value);
            Ok(vec![vec![value]])
        };
        while m.encode(lane, at.clone(), &mut run).unwrap() {}
        ran
    }

    /// A request's images and clips take the rows its prompt has for them, whichever kind comes first, and
    /// each is encoded in front of the tiles that read it.
    #[test]
    fn images_and_clips_of_a_lane_take_the_rows_of_their_own_runs() {
        for both_ways in [true, false] {
            let (mut m, pad) = media(both_ways);
            let vs = m.images.spec.clone();
            // an image of 2 x 1 tokens, two clips of 3, and an image of 1 x 1 far behind them
            let mut prompt = vec![5, pad, pad, 6, 7, 7, 7, 8, 7, 7, 7, 5];
            prompt.resize(2000, 5);
            prompt.extend([pad, 6]);
            let (sound, other) = (clip(3, 0.5), clip(3, 0.25));
            m.images.inputs.bring(1, vec![image(&vs, (2, 1), 21), image(&vs, (1, 1), 22)]);
            m.audio.as_mut().unwrap().1.bring(1, vec![sound.clone(), other.clone()]);
            m.begin(1, &prompt).unwrap();
            let (a, b) = (sound.values[0], other.values[0]);
            assert_eq!(m.placed(1).spans, [(1, 2), (4, 3), (8, 3), (2000, 1)]);
            assert_eq!(m.placed(1).blocks, if both_ways { vec![(1, 2), (2000, 1)] } else { vec![] });
            assert_eq!(m.marks(1).iter().map(|id| (id.start, id.len, id.rows > 0)).collect::<Vec<_>>(), [(1, 2, true), (4, 3, false), (8, 3, false), (2000, 1, true)]);
            assert_eq!(encoded(&mut m, 1, tiles_at(0, 4096)), [21, a, b]);
            let rows = |m: &Media, lane: usize| m.placed(lane).rows.iter().map(|r| r.as_ref().map(|r| r[0])).collect::<Vec<_>>();
            assert_eq!(rows(&m, 1), [Some(21), Some(a), Some(b), None]);
            assert_eq!(encoded(&mut m, 1, tiles_at(1024, 4096)), [22]);
            assert_eq!(rows(&m, 1), [Some(21), Some(a), Some(b), Some(22)]);
            assert_eq!((m.images.inputs.lane(1).report().unwrap().images, m.heard(1).unwrap().starts_with("2 clips of 6 soft tokens, 0 reused")), (2, true));
            // the lane beside it has none, and neither has the lane's next request without any
            m.begin(0, &[1, 2, 3]).unwrap();
            assert!(!m.encode(0, 0..1024, |_| panic!("nothing to encode")).unwrap() && m.placed(0).spans.is_empty() && m.heard(0).is_none());
            m.begin(1, &[1, 2, 3]).unwrap();
            assert!(m.placed(1).spans.is_empty() && m.placed(1).blocks.is_empty() && m.marks(1).is_empty() && m.images.inputs.lane(1).report().is_none());
        }
    }

    /// A request whose prompt has not the rows for what it brought is refused, and leaves nothing behind.
    #[test]
    fn a_refused_request_leaves_the_lane_without_images_and_clips() {
        let (mut m, pad) = media(true);
        let vs = m.images.spec.clone();
        for prompt in [vec![5, 7, 7, 7], vec![pad, 5], vec![pad, 5, 7, 7], vec![pad, pad, 5, 7, 7, 7]] {
            m.images.inputs.bring(0, vec![image(&vs, (1, 1), 21)]);
            m.audio.as_mut().unwrap().1.bring(0, vec![clip(3, 0.5)]);
            assert!(m.begin(0, &prompt).is_err(), "{prompt:?}");
            assert!(m.placed(0).spans.is_empty() && m.images.inputs.brought(0).is_empty());
            m.begin(0, &[5, 6]).unwrap();
        }
        assert!(m.begin(0, &[5, pad]).is_err(), "a placeholder without an image");
    }

    /// The last tile of a full context starts early, so it reads images in front of its first new row.
    #[test]
    fn the_rows_of_a_submission_are_two_tiles_or_the_context_s_last_ones() {
        assert_eq!((tiles_at(0, 4096), tiles_at(1024, 4096)), (0..1024, 1024..2048));
        assert_eq!(tiles_at(3700, 4096).start, 4096 - TILE as usize);
        for at in [0, 700, 3500, 3584, 3700, 4094] {
            let cut = super::super::image::cut(at, 4095, 4096, &[]);
            let next = super::super::image::cut(cut.end.min(4094), 4095, 4096, &[]);
            let rows = tiles_at(at, 4096);
            assert!(rows.start <= cut.start && cut.end <= rows.end && rows.start <= next.start && next.end <= rows.end, "{at}");
        }
    }
}

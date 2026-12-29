//! Images of a Direct request, for every family: the sizes a load admits, the frame that carries
//! them to the worker that owns the card, and the rows they take in a prompt.
use super::direct_wire::{bad, Link};
use super::qwen3::prefix_cache::{pixel_digest, ImageId};
use super::EngineConfig;
use crate::vision::{preprocess::checked_direct_image, PreparedImage, VisionReport, VisionSpec};
use std::{borrow::Borrow, io};

/// Most values one image may hold.
const MOST_VALUES: usize = 1 << 28;

/// The images a load admits: patches of one, soft tokens of a request.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ImageLimits {
    family: &'static str,
    patches: u64,
    pub(super) tokens: usize,
}

impl ImageLimits {
    /// The limits of a load of `cfg`: `--vision-max-patches` for an image, `--vision-max-tokens`
    /// (by default one largest image) for a request, inside its context.
    pub(super) fn new(family: &'static str, cfg: &EngineConfig, vision: Option<&VisionSpec>) -> Self {
        let patches = cfg.vision_max_patches;
        let merge = vision.map_or(1, |v| v.merge.max(1));
        let tokens = match cfg.vision_max_tokens {
            0 => patches / merge / merge,
            n => n,
        };
        Self { family, patches, tokens: tokens.min(cfg.max_ctx) as usize }
    }

    /// The values of `image`, whose tokens come off `left`.
    // TODO(rusty-bends-overhaul): bound each patch grid and the sum of all merged rows before
    // reading the corresponding pixel payload.
    pub(super) fn size(&self, vs: Option<&VisionSpec>, image: &PreparedImage, left: &mut usize) -> io::Result<usize> {
        let vs = vs.ok_or_else(|| bad(format!("{} Direct takes no images on this load", self.family)))?;
        let values = checked_direct_image(vs, image, left)?;
        if image.n_patches() as u64 > self.patches || values > MOST_VALUES {
            let n = image.n_patches();
            return Err(bad(format!("an image of {n} patches exceeds the {} this load is planned for (--vision-max-patches)", self.patches)));
        }
        Ok(values)
    }

    /// Refuses a request's images when one is incomplete, too large, or their sum is.
    pub(super) fn validate(&self, vs: Option<&VisionSpec>, images: &[PreparedImage]) -> Result<(), String> {
        let mut left = self.tokens;
        for image in images {
            if self.size(vs, image, &mut left).map_err(|e| e.to_string())? != image.pixels.len() {
                return Err(format!("incomplete {} image", self.family));
            }
        }
        Ok(())
    }

    /// Puts the images of the next requests, each with its own, into `pending`, in place of what waited.
    // TODO(rusty-bends-overhaul): only images inside the load's limits ever wait, and a refused
    // request leaves none.
    pub(super) fn bring(&self, vs: Option<&VisionSpec>, requests: Vec<Vec<PreparedImage>>, pending: &mut Vec<Vec<PreparedImage>>) -> Result<(), String> {
        pending.clear();
        requests.iter().try_for_each(|own| self.validate(vs, own))?;
        *pending = requests;
        Ok(())
    }
}

impl Link {
    /// The images of the request that follows, in prompt order.
    pub(super) fn send_images(&mut self, images: &[PreparedImage]) -> io::Result<()> {
        self.send_u64(images.len() as u64)?;
        for im in images {
            for n in [im.src_width, im.src_height, im.width, im.height] {
                self.send_u64(n as u64)?;
            }
            self.send_bf16(&im.pixels)?;
        }
        Ok(())
    }

    /// [`Link::send_images`] on the worker's side, each checked against `limits` before its pixels
    /// are read.
    pub(super) fn recv_images(&mut self, limits: &ImageLimits, vs: Option<&VisionSpec>) -> io::Result<Vec<PreparedImage>> {
        let count = self.recv_u64()?;
        let mut left = limits.tokens;
        if count > left as u64 {
            return Err(bad("worker image count too large"));
        }
        let mut images = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let vs = vs.ok_or_else(|| bad("a text load received images"))?;
            let mut side = || self.recv_u64().and_then(|n| u32::try_from(n).map_err(|_| bad("worker image side too long"))).map(|n| n as usize);
            let (src, w, h) = ((side()?, side()?), side()?, side()?);
            let mut im = PreparedImage::sized(src, w, h, vs);
            im.pixels = self.recv_bf16(limits.size(Some(vs), &im, &mut left)?)?;
            images.push(im);
        }
        Ok(images)
    }

    /// What the encoder did for the finished request (`None`: it had no images).
    pub(super) fn send_vision_report(&mut self, r: Option<&VisionReport>) -> io::Result<()> {
        self.tag(u8::from(r.is_some()))?;
        let Some(r) = r else { return Ok(()) };
        for n in [r.images as u64, r.reused_images as u64, r.patches, r.image_tokens, r.rope_rows, r.rope_delta as u64] {
            self.send_u64(n)?;
        }
        for ms in [r.prep_ms, r.encode_ms, r.compile_ms, r.rope_ms] {
            self.send_f64(ms)?;
        }
        Ok(())
    }

    pub(super) fn recv_vision_report(&mut self) -> io::Result<Option<VisionReport>> {
        match self.code()? {
            0 => return Ok(None),
            1 => {}
            _ => return Err(bad("invalid worker flag")),
        }
        let (images, reused_images) = (self.recv_u64()? as usize, self.recv_u64()? as usize);
        Ok(Some(VisionReport {
            images,
            reused_images,
            patches: self.recv_u64()?,
            image_tokens: self.recv_u64()?,
            rope_rows: self.recv_u64()?,
            rope_delta: self.recv_u64()? as i64,
            prep_ms: self.recv_f64()?,
            encode_ms: self.recv_f64()?,
            compile_ms: self.recv_f64()?,
            rope_ms: self.recv_f64()?,
        }))
    }
}

/// The runs `(first row, rows)` of placeholder rows (`pad`) in a prompt, one for each of `images`
/// in order; refused unless each run has exactly its image's tokens.
// TODO(rusty-bends-overhaul): the runs are the prompt's placeholder rows, all of them, in order,
// and run i has the token count of image i.
pub(super) fn image_runs(prompt: &[i32], pad: impl Fn(i32) -> bool, images: &[impl Borrow<PreparedImage>]) -> Result<Vec<(usize, usize)>, String> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (i, _) in prompt.iter().enumerate().filter(|(_, &t)| pad(t)) {
        match runs.last_mut() {
            Some((start, len)) if *start + *len == i => *len += 1,
            _ => runs.push((i, 1)),
        }
    }
    if runs.len() != images.len() {
        return Err(format!("prompt holds {} image placeholder runs for {} encoder inputs", runs.len(), images.len()));
    }
    for (image, &(start, len)) in images.iter().zip(&runs) {
        let im: &PreparedImage = image.borrow();
        if im.n_tokens() != len {
            return Err(format!("the image placeholder run of {len} tokens at row {start} does not match its image of {} tokens", im.n_tokens()));
        }
    }
    Ok(runs)
}

/// The images of a prompt as the table of kept prompts compares them.
pub(super) fn image_ids(images: &[impl Borrow<PreparedImage>], runs: &[(usize, usize)]) -> Vec<ImageId> {
    let id = |(im, &(start, len)): (&PreparedImage, &(usize, usize))| ImageId {
        start: start as u64,
        len: len as u64,
        rows: im.grid_h as u64,
        cols: im.grid_w as u64,
        pixels: pixel_digest(&im.pixels, (im.grid_h, im.grid_w)),
    };
    images.iter().map(Borrow::borrow).zip(runs).map(id).collect()
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use std::os::unix::net::UnixStream;

    /// An image of `tokens` rows and columns whose values are all `v`.
    pub(crate) fn image(vs: &VisionSpec, tokens: (usize, usize), v: u16) -> PreparedImage {
        let side = (vs.patch * vs.merge) as usize;
        let mut im = PreparedImage::sized((7, 9), tokens.1 * side, tokens.0 * side, vs);
        im.pixels = vec![v; im.n_patches() * vs.patch_row() as usize];
        im
    }

    pub(crate) fn cfg(vs: &VisionSpec, most: u64, tokens: u64) -> EngineConfig {
        let mut c = EngineConfig::new("model".into(), "kernels".into());
        c.max_ctx = 64;
        c.vision_max_patches = most * vs.merge * vs.merge;
        c.vision_max_tokens = tokens;
        c
    }

    #[test]
    fn images_and_their_report_cross_the_link_and_oversized_ones_do_not() {
        let vs = crate::vision::test_util::qwen38_vision_spec();
        let limits = ImageLimits::new("Test", &cfg(&vs, 6, 8), Some(&vs));
        let sent = vec![image(&vs, (2, 3), 5), image(&vs, (1, 2), 6)];
        limits.validate(Some(&vs), &sent).unwrap();
        let (a, b) = UnixStream::pair().unwrap();
        let (mut a, mut b) = (Link::new(a).unwrap(), Link::new(b).unwrap());
        let report = VisionReport { images: 2, reused_images: 1, patches: 32, image_tokens: 8, prep_ms: 1.5, encode_ms: 2.5, rope_delta: -3, ..Default::default() };
        let sender = {
            let (sent, report) = (sent.clone(), report.clone());
            std::thread::spawn(move || {
                a.send_images(&sent).unwrap();
                a.send_vision_report(Some(&report)).unwrap();
                a.send_vision_report(None).unwrap();
                a.send_images(&sent).unwrap();
                a.flush().unwrap();
                a
            })
        };
        assert_eq!(b.recv_images(&limits, Some(&vs)).unwrap(), sent);
        assert_eq!(b.recv_vision_report().unwrap(), Some(report));
        assert_eq!(b.recv_vision_report().unwrap(), None);
        // a load planned for a smaller image refuses it before it reads a pixel
        let small = ImageLimits::new("Test", &cfg(&vs, 5, 8), Some(&vs));
        assert!(b.recv_images(&small, Some(&vs)).is_err());
        drop(b);
        let _ = sender.join();
        assert!(limits.validate(Some(&vs), &[image(&vs, (2, 3), 1), image(&vs, (1, 3), 1)]).is_err(), "9 tokens of 8");
        assert!(limits.validate(None, &sent).is_err());
        // The texts of one batch: each has the whole limit, and one too many leaves none waiting.
        let mut waiting = vec![];
        limits.bring(Some(&vs), vec![sent.clone(), vec![], sent.clone()], &mut waiting).unwrap();
        assert_eq!(waiting.iter().map(Vec::len).collect::<Vec<_>>(), [2, 0, 2]);
        limits.bring(None, vec![vec![], vec![]], &mut waiting).unwrap();
        assert!(limits.bring(None, vec![vec![], sent.clone()], &mut waiting).is_err());
        assert!(waiting.is_empty());
        limits.bring(Some(&vs), vec![sent.clone()], &mut waiting).unwrap();
        assert!(limits.bring(Some(&vs), vec![sent, vec![image(&vs, (1, 7), 1)]], &mut waiting).is_err());
        assert!(waiting.is_empty());
    }

    #[test]
    fn placeholder_runs_match_their_images() {
        let vs = crate::vision::test_util::qwen38_vision_spec();
        let images = [image(&vs, (1, 3), 1), image(&vs, (1, 1), 2)];
        let runs = |p: &[i32]| image_runs(p, |t| t == 9, &images);
        assert_eq!(runs(&[1, 9, 9, 9, 2, 9]).unwrap(), vec![(1, 3), (5, 1)]);
        assert!(runs(&[1, 9, 9, 9, 9]).is_err(), "two images need two runs");
        assert!(runs(&[9, 9, 1, 9]).is_err(), "a run shorter than its image");
        assert!(image_runs(&[1, 2], |t| t == 9, &images[..0]).unwrap().is_empty());
        let ids = image_ids(&images, &[(1, 3), (5, 1)]);
        assert_eq!((ids[0].start, ids[0].len, ids[1].start), (1, 3, 5));
        assert_ne!(ids[0].pixels, ids[1].pixels);
    }
}

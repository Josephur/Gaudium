//! Image and audio input of Gemma 4 Direct: the embedders that turn an image or a clip into soft
//! tokens, and where the prompt's tiles are cut so that they hold its images.
//!
//! The unified sizes (12B) have no vision tower: a soft token is a function of its own 48 x 48
//! pixels. Its two matrix products run on the card, the norms and the position rows between them
//! on the host, rounded where the reference rounds. A soft token of a clip is a frame of its samples,
//! through the same norm and one product.
//!
//! In the sliding layers the rows of an image attend each other both ways. A tile whose rows
//! include an image holds all of it, so its keys are in the ring when the tile's softmax reads
//! them, and `ext` tells the softmax how far past its own position each row sees. Tiles run in
//! pairs as for text. A clip's rows attend backwards only, like text: a tile may end inside it.
use super::plan::{Embedder, Soft, TILE};
use super::reuse::INTERVAL;
use super::runtime::{Resident, Result};
use crate::engine::direct_audio::Clip;
use crate::engine::gemma4::vision::run::{bf16_of, bf16_vals, G4vGeo};
use crate::engine::gemma4::vision::{graphs::LN_EPS, merged_positions, G4vDims, G4vKind};
use crate::engine::qwen4::direct::device::Lease;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::safetensors::SafetensorsStore;
use crate::vision::host_vit::{host_vision_threads, layer_norm_rows, LayerNormWeights};
use crate::vision::PreparedImage;
use std::sync::Arc;

/// The embedder's sizes on a load with the image input `geo`, and clips of `samples` a soft token.
pub(super) fn sizes(geo: &G4vGeo, samples: Option<u64>) -> std::result::Result<Soft, String> {
    if geo.d.kind != G4vKind::Unified {
        return Err("Gemma 4 Direct runs the image input of the unified sizes; this one's vision tower is not there yet, so load it text only (--no-vision when serving)".into());
    }
    let word = |n: u64| u32::try_from(n).map_err(|_| "Gemma 4 Direct image sizes past 32 bits".to_string());
    let soft = Soft { budget: word(geo.budget)?, values: word(geo.d.row_len())?, hid: word(geo.d.hid)?, samples: samples.map(word).transpose()? };
    if soft.budget > TILE {
        return Err(format!(
            "Gemma 4 Direct reads an image inside one prompt tile of {TILE} rows; --vision-max-patches {} lets one take {} (at most {})",
            geo.budget * geo.d.ppt(),
            soft.budget,
            u64::from(TILE) * geo.d.ppt()
        ));
    }
    Ok(soft)
}

/// The host's share of the embedder.
pub(super) struct Encoder {
    d: G4vDims,
    norms: [LayerNormWeights; 3],
    bias: Vec<f32>,
    positions: Vec<u16>,
}

impl Encoder {
    pub(super) fn load(store: &SafetensorsStore, d: G4vDims) -> std::result::Result<Self, String> {
        let raw = |name: &str, n: u64| -> std::result::Result<Vec<u16>, String> { Ok(bf16_vals(&bf16_of(store, &format!("model.vision_embedder.{name}"), n)?).collect()) };
        let f32s = |name: &str, n: u64| -> std::result::Result<Vec<f32>, String> { Ok(raw(name, n)?.into_iter().map(bf16_to_f32).collect()) };
        let norm = |name: &str, n: u64| -> std::result::Result<LayerNormWeights, String> { Ok(LayerNormWeights { w: f32s(&format!("{name}.weight"), n)?, b: f32s(&format!("{name}.bias"), n)?, eps: LN_EPS }) };
        Ok(Self {
            norms: [norm("patch_ln1", d.row_len())?, norm("patch_ln2", d.hid)?, norm("pos_norm", d.hid)?],
            bias: f32s("patch_dense.bias", d.hid)?,
            positions: raw("pos_embedding", d.npos * 2 * d.hid)?,
            d,
        })
    }

    /// `bf16(LayerNorm(x))` of whole rows.
    fn norm(&self, which: usize, x: &[u16]) -> Vec<u16> {
        let ln = &self.norms[which];
        let dim = ln.w.len();
        let wide: Vec<f32> = x.iter().map(|&v| bf16_to_f32(v)).collect();
        let mut out = vec![0f32; wide.len()];
        layer_norm_rows(&wide, &mut out, ln, x.len() / dim, dim, host_vision_threads().min(16), &|| false);
        out.into_iter().map(f32_to_bf16_rne).collect()
    }

    /// The soft tokens of `im`: bf16 rows as wide as the decoder's padded hidden rows.
    pub(super) fn encode(&self, r: &mut Resident, e: &Embedder, im: &PreparedImage, lease: &Lease) -> Result<Vec<u16>> {
        let (rows, pool, hid) = (im.n_tokens(), self.d.pool as usize, self.d.hid as usize);
        if rows == 0 || rows > e.size.budget as usize || im.pixels.len() != rows * e.size.values as usize {
            return Err(format!("an image of {rows} soft tokens and {} values for an embedder of {}", im.pixels.len(), e.size.budget).into());
        }
        let sum = r.soft_dense(&self.norm(0, &im.pixels), lease)?;
        let dense: Vec<u16> = sum[..rows * hid].iter().zip(self.bias.iter().cycle()).map(|(s, b)| f32_to_bf16_rne(s + b)).collect();
        let at = merged_positions(&self.positions, self.d.npos as usize, hid, im.grid_h / pool, im.grid_w / pool)?;
        let placed: Vec<u16> = self.norm(1, &dense).iter().zip(&at).map(|(&x, &p)| f32_to_bf16_rne(bf16_to_f32(x) + bf16_to_f32(p))).collect();
        let normed = rms_norm(&self.norm(2, &placed), hid, self.d.eps, e.proj.k as usize);
        let mut out = r.soft_project(&normed, lease)?;
        out.truncate(rows * e.proj.n as usize);
        finite(out)
    }
}

/// The soft tokens of `clip`, as [`Encoder::encode`] gives an image's; `eps` is the norm's.
// TODO(rusty-bends-overhaul): row i of the result is the product of frame i alone, whichever run
// of the program it falls in.
pub(super) fn encode_clip(r: &mut Resident, e: &Embedder, eps: f32, clip: &Clip, lease: &Lease) -> Result<Vec<u16>> {
    let w = e.audio.ok_or("this load takes no audio")?;
    let (width, k, n) = (w.src[1] as usize, w.k as usize, w.n as usize);
    if clip.tokens == 0 || clip.values.len() != clip.tokens * width {
        return Err(format!("a clip of {} soft tokens and {} values for frames of {width}", clip.tokens, clip.values.len()).into());
    }
    let mut out = Vec::with_capacity(clip.tokens * n);
    for part in clip.values.chunks(e.size.rows() as usize * width) {
        let rows = r.clip_project(&rms_norm(part, width, eps, k), lease)?;
        out.extend_from_slice(rows.get(..part.len() / width * n).ok_or("a clip's product is shorter than the clip")?);
    }
    finite(out)
}

fn finite(rows: Vec<u16>) -> Result<Vec<u16>> {
    if rows.iter().any(|v| v & 0x7f80 == 0x7f80) {
        return Err("the image and audio embedder produced a value that is not finite".into());
    }
    Ok(rows)
}

/// `bf16(x rsqrt(mean(x^2) + eps))` of each row of `width`, at a pitch of `pitch`, zero between.
fn rms_norm(x: &[u16], width: usize, eps: f32, pitch: usize) -> Vec<u16> {
    let mut out = vec![0u16; x.len() / width * pitch];
    for (row, dst) in x.chunks_exact(width).zip(out.chunks_exact_mut(pitch)) {
        let mean = row.iter().map(|&v| f64::from(bf16_to_f32(v)).powi(2)).sum::<f64>() / width as f64;
        let r = 1.0 / (mean + f64::from(eps)).sqrt();
        for (y, &v) in dst.iter_mut().zip(row) {
            *y = f32_to_bf16_rne((f64::from(bf16_to_f32(v)) * r) as f32);
        }
    }
    out
}

/// The images and clips of a request: the rows `(first, count)` each takes in the prompt, in order,
/// and their soft tokens (absent for one whose rows all came from a kept prompt).
#[derive(Default)]
pub(super) struct Placed {
    pub(super) spans: Vec<(usize, usize)>,
    pub(super) rows: Vec<Option<Arc<Vec<u16>>>>,
    /// The spans of the images alone: their rows attend each other both ways, so a tile holds an
    /// image whole.
    pub(super) blocks: Vec<(usize, usize)>,
}

/// One prompt tile: it runs the rows `start .. start + TILE`, computes the prompt's rows up to
/// `end`, and the ones before `at` a second time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cut {
    pub(super) start: usize,
    pub(super) end: usize,
}

/// The tile of a `len`-row prompt that continues at row `at`. Without images it is the next
/// [`TILE`] rows. With images it ends before one it could not hold whole, and at the next position
/// prompt reuse may keep. A tile must lie inside the `ctx` positions, so one near their end starts
/// early.
// TODO(rusty-bends-overhaul): from at < len, the cut ends past `at`, holds at most TILE rows, lies
// inside the context, contains row `at`, and no block of at most TILE rows that starts at or
// after `at` crosses its end.
pub(super) fn cut(at: usize, len: usize, ctx: usize, blocks: &[(usize, usize)]) -> Cut {
    let (tile, grid) = (TILE as usize, INTERVAL as usize);
    let mut end = (at + tile).min(len);
    if !blocks.is_empty() {
        end = end.min((at / grid + 1) * grid);
        if let Some(&(first, n)) = blocks.iter().find(|&&(first, n)| first < end && end < first + n) {
            end = if first > at { first } else { (first + n).min(at + tile).min(len) };
        }
    }
    Cut { start: at.min(ctx.saturating_sub(tile)), end }
}

impl Cut {
    /// By row of the tile, how many positions after its own it attends in a sliding layer.
    // TODO(rusty-bends-overhaul): row p of block [a, a + n) sees up to a + n - 1 and never past
    // the tile's end; every other row sees nothing after itself.
    pub(super) fn ext(&self, blocks: &[(usize, usize)]) -> Vec<u32> {
        let mut v = vec![0u32; TILE as usize];
        for (first, n) in blocks.iter().copied() {
            let last = (first + n).min(self.end);
            for p in first.max(self.start)..last {
                v[p - self.start] = (last - 1 - p) as u32;
            }
        }
        v
    }

    /// The rows of the tile that `spans` cover: `(row of the tile, span, row of the span, rows)`.
    pub(super) fn parts(&self, spans: &[(usize, usize)]) -> Vec<[usize; 4]> {
        let part = |(i, &(first, n)): (usize, &(usize, usize))| {
            let (a, b) = (first.max(self.start), (first + n).min(self.end));
            (a < b).then(|| [a - self.start, i, a - first, b - a])
        };
        spans.iter().enumerate().filter_map(part).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cuts(from: usize, len: usize, ctx: usize, blocks: &[(usize, usize)]) -> Vec<Cut> {
        let (mut at, mut v) = (from, Vec::new());
        while at < len {
            let c = cut(at, len, ctx, blocks);
            assert!(c.end > at && c.start <= at && c.end - c.start <= TILE as usize && c.start + TILE as usize <= ctx, "{c:?} at {at}");
            v.push(c);
            at = c.end;
        }
        v
    }

    #[test]
    fn a_text_prompt_is_cut_every_tile() {
        let c = cuts(0, 1300, 4096, &[]);
        assert_eq!(c.iter().map(|c| (c.start, c.end)).collect::<Vec<_>>(), vec![(0, 512), (512, 1024), (1024, 1300)]);
    }

    #[test]
    fn no_cut_crosses_an_image_and_the_kept_positions_come_back() {
        // images across a tile's end, across a kept position, adjacent, at the prompt's end
        let blocks = [(400, 280), (1000, 256), (1256, 280), (3000, 1), (3800, 295)];
        let len = 4095;
        let c = cuts(0, len, 4096, &blocks);
        for c in &c {
            for &(a, n) in &blocks {
                assert!(c.end <= a || c.end >= a + n, "{c:?} cuts the image at {a}");
            }
        }
        assert_eq!((c[0].end, c[1].end), (400, 912));
        assert!(c.iter().any(|c| c.end == 2048) && c.iter().any(|c| c.end == 3072));
        // The last tile starts early: the context has no row behind it.
        assert_eq!(c.last().map(|c| (c.start, c.end)), Some((4096 - 512, len)));
        // A prompt that continues from a kept position runs the tiles a cold one runs there.
        let cold: Vec<Cut> = c.iter().copied().filter(|c| c.end > 2048).collect();
        assert_eq!(cuts(2048, len, 4096, &blocks), cold);
        // and a longer prompt that starts the same way is cut the same below the shorter's end
        let long = cuts(0, 9000, 12288, &blocks);
        assert_eq!(long[..c.len() - 1], c[..c.len() - 1]);
    }

    #[test]
    fn every_image_row_sees_the_rest_of_its_image() {
        let blocks = [(10, 4), (100, 2)];
        let c = cut(0, 300, 4096, &blocks);
        let ext = c.ext(&blocks);
        assert_eq!((&ext[9..15], &ext[99..103]), (&[0, 3, 2, 1, 0, 0][..], &[0, 1, 0, 0][..]));
        assert_eq!(ext.iter().sum::<u32>(), 7);
        assert_eq!(c.parts(&blocks), vec![[10, 0, 0, 4], [100, 1, 0, 2]]);
        // a tile that starts inside an image it already read once
        let late = Cut { start: 12, end: 300 };
        assert_eq!(late.parts(&blocks)[0], [0, 0, 2, 2]);
        assert_eq!(&late.ext(&blocks)[..3], &[1, 0, 0]);
    }

    #[test]
    fn a_clip_may_cross_a_tile_that_an_image_may_not() {
        // a clip across the first tile's end, an image behind it, a clip to the prompt's end
        let p = Placed { spans: vec![(300, 750), (1052, 256), (1310, 90)], rows: vec![], blocks: vec![(1052, 256)] };
        let c = cuts(0, 1400, 4096, &p.blocks);
        assert_eq!(c.iter().map(|c| (c.start, c.end)).collect::<Vec<_>>(), vec![(0, 512), (512, 1024), (1024, 1400)]);
        let parts: Vec<_> = c.iter().map(|c| c.parts(&p.spans)).collect();
        assert_eq!(parts, vec![vec![[300, 0, 0, 212]], vec![[0, 0, 212, 512]], vec![[0, 0, 724, 26], [28, 1, 0, 256], [286, 2, 0, 90]]]);
        // every soft token lands once, and only the image's rows see past themselves
        assert_eq!(parts.iter().flatten().map(|p| p[3]).sum::<usize>(), 750 + 256 + 90);
        assert!(c[0].ext(&p.blocks).iter().chain(&c[1].ext(&p.blocks)).all(|&n| n == 0));
        assert_eq!(c[2].ext(&p.blocks).iter().sum::<u32>(), 255 * 256 / 2);
        // clips alone leave the tiles of a text prompt as they are
        assert_eq!(cuts(0, 1300, 4096, &[]).len(), 3);
    }

    #[test]
    fn a_weightless_norm_leaves_unit_mean_square_and_zero_padding() {
        let x: Vec<u16> = [3.0f32, 4.0, 0.0, 0.0].iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let y: Vec<f32> = rms_norm(&x, 4, 0.0, 6).into_iter().map(bf16_to_f32).collect();
        assert!((y[0] - 1.2).abs() < 0.01 && (y[1] - 1.6).abs() < 0.01);
        assert_eq!(y[2..], [0.0; 4]);
    }

    /// The reader, the frames, the norm and the checkpoint's matrix together, without a card, against
    /// the rows of `tests/data/audio/make_raw_refs.py`.
    #[test]
    #[ignore = "needs GAUDIUM_G4A_MODEL, GAUDIUM_G4A_CLIP and GAUDIUM_G4A_ROWS"]
    fn a_clips_soft_tokens_match_a_reference() {
        let path = |name: &str| std::path::PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name}")));
        let model = path("GAUDIUM_G4A_MODEL");
        let (d, budget) = crate::engine::gemma4::audio::audio_model(&model, 750).unwrap().unwrap();
        let clip: Clip = crate::engine::gemma4::audio::clip_from_wav(&d, &budget, &std::fs::read(path("GAUDIUM_G4A_CLIP")).unwrap()).unwrap().into();
        let (k, n) = (d.spt as usize, d.dec_hid as usize);
        let store = SafetensorsStore::open(&model).unwrap();
        let w: Vec<f64> = bf16_vals(&bf16_of(&store, "model.embed_audio.embedding_projection.weight", d.spt * d.dec_hid).unwrap()).map(|v| f64::from(bf16_to_f32(v))).collect();
        let want: Vec<u16> = std::fs::read(path("GAUDIUM_G4A_ROWS")).unwrap().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
        assert_eq!(want.len(), clip.tokens * n);
        let normed: Vec<f64> = rms_norm(&clip.values, k, d.eps, k).into_iter().map(|v| f64::from(bf16_to_f32(v))).collect();
        let mut differ = 0;
        for (x, want) in normed.chunks_exact(k).zip(want.chunks_exact(n)) {
            let got = w.chunks_exact(k).map(|w| f32_to_bf16_rne(x.iter().zip(w).map(|(x, w)| x * w).sum::<f64>() as f32));
            differ += got.zip(want).filter(|(got, want)| got != *want).count();
        }
        assert!(differ * 1000 <= want.len(), "{differ} of {} values differ", want.len());
        eprintln!("{} soft tokens, {differ} of {} values differ", clip.tokens, want.len());
    }

    #[test]
    fn a_tower_or_an_image_wider_than_a_tile_is_refused() {
        let one = |kind| -> std::result::Result<Soft, String> { sizes(&super::super::tests::geo(kind, 280), Some(640)) };
        assert_eq!(one(G4vKind::Unified).unwrap(), Soft { budget: 280, values: 6912, hid: 3840, samples: Some(640) });
        assert!(one(G4vKind::Tower).unwrap_err().contains("tower"));
        assert!(sizes(&super::super::tests::geo(G4vKind::Unified, 1120), None).unwrap_err().contains("--vision-max-patches"));
    }
}

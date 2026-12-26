//! Image and audio input of Gemma 4 Direct: the embedders that turn an image or a clip into soft
//! tokens, and where the prompt's tiles are cut so that they hold its images.
//!
//! The unified sizes (12B) have no vision tower: a soft token is a function of its own 48 x 48
//! pixels. Its two matrix products run on the card, the norms and the position rows between them
//! on the host, rounded where the reference rounds. The larger sizes put a vision tower in front:
//! the shared encoder ([`crate::engine::direct_vit`]) runs its layers on the card, and the host
//! embeds the patches and pools the rows. A soft token of a clip is a frame of its samples,
//! through the same norm and one product.
//!
//! In the sliding layers of 12B and 31B the rows of an image attend each other both ways
//! ([`crate::engine::gemma4::G4Dims::image_blocks`]). A tile whose rows
//! include such an image holds all of it, so its keys are in the ring when the tile's softmax reads
//! them, and `ext` tells the softmax how far past its own position each row sees. Tiles run in
//! pairs as for text. A clip's rows, and an image's of the smaller sizes, attend backwards only, like
//! text: a tile may end inside them.
use super::plan::{Embedder, Mat, Soft, TILE};
use super::reuse::INTERVAL;
use super::runtime::{Resident, Result};
use crate::engine::direct_audio::Clip;
use crate::engine::direct_lanes::Refused;
use crate::engine::direct_vit::rows::{par_rows, wide};
use crate::engine::direct_vit::{Bounds, DirectVit, Form, LayerWeights, Norm, Patches, Projection, SandwichWeights, Tower};
use crate::engine::gemma4::vision::run::{bf16_of, bf16_vals, layer_bound, layer_tensor, G4vGeo};
use crate::engine::gemma4::vision::{graphs::LN_EPS, merged_positions, tower_pairs, tower_positions, tower_table_holds, G4vDims, G4vKind};
use crate::engine::qwen4::direct::device::Lease;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::hostmem::Stage;
use crate::safetensors::SafetensorsStore;
use crate::vision::host_vit::{gemm_bf16_linear, host_vision_threads, layer_norm_rows, LayerNormWeights, PackedLinear};
use crate::vision::PreparedImage;
use g2cf_exec::runtime::dag::DagSession;
use std::sync::Arc;

/// The embedder's sizes on a load with the image input `geo`, and clips of `samples` a soft token.
pub(super) fn sizes(geo: &G4vGeo, samples: Option<u64>) -> std::result::Result<Soft, String> {
    let word = |n: u64| u32::try_from(n).map_err(|_| "Gemma 4 Direct image sizes past 32 bits".to_string());
    let values = (geo.d.kind == G4vKind::Unified).then(|| word(geo.d.row_len())).transpose()?;
    let soft = Soft { budget: word(geo.budget)?, values, hid: word(geo.d.hid)?, samples: samples.map(word).transpose()? };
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

/// The vision tower in front of the embedder, for the largest image of `geo`; none of the unified
/// sizes.
pub(super) fn tower(geo: &G4vGeo) -> std::result::Result<Option<Tower>, String> {
    let d = &geo.d;
    if d.kind != G4vKind::Tower {
        return Ok(None);
    }
    let word = |n: u64| u32::try_from(n).map_err(|_| "Gemma 4 vision tower sizes past 32 bits".to_string());
    let patches = geo.budget * d.ppt();
    Tower::check_patches(patches)?;
    Ok(Some(Tower {
        form: Form::Sandwich,
        width: word(d.hid)?,
        heads: word(d.nh)?,
        head_dim: word(d.dh)?,
        // one half of a head turns with the patch's column, the other with its row
        turns: 2,
        mlp: word(d.inter)?,
        whole: vec![true; d.layers as usize],
        eps: d.eps,
        last_norm: true,
        lead: 0,
        gelu_tanh: true,
        clips: d.clipped,
        slots: Tower::slots_for(patches, 1),
        merge: word(d.ppt())?,
        adapter: vec![],
        adapter_tanh: false,
        taps: vec![],
        activations: 0,
    }))
}

type Reply<T> = std::result::Result<T, String>;

fn bf16s(store: &SafetensorsStore, name: &str, n: u64) -> Reply<Vec<u16>> {
    Ok(bf16_vals(&bf16_of(store, name, n)?).collect())
}

fn f32s(store: &SafetensorsStore, name: &str, n: u64) -> Reply<Vec<f32>> {
    Ok(bf16s(store, name, n)?.into_iter().map(bf16_to_f32).collect())
}

/// The bounds of the projections of layer `i`. Projections that read the same rows have one range.
fn bounds(i: u64, bound: impl Fn(&str, &str) -> Reply<u16>) -> Reply<Bounds> {
    let range = |p: &str, [lo, hi]: [&str; 2]| Ok::<_, String>([bf16_to_f32(bound(p, lo)?), bf16_to_f32(bound(p, hi)?)]);
    let (into, out) = (|p: &str| range(p, ["imin", "imax"]), |p: &str| range(p, ["omin", "omax"]));
    let shared = |ps: &[&str]| -> Reply<[f32; 2]> {
        let first = into(ps[0])?;
        for p in &ps[1..] {
            if into(p)? != first {
                return Err(format!("vision layer {i} bounds the inputs of {} and {p} differently", ps[0]));
            }
        }
        Ok(first)
    };
    Ok(Bounds {
        heads_in: shared(&["q", "k", "v"])?,
        heads: [out("q")?, out("k")?, out("v")?],
        out: [into("o")?, out("o")?],
        mlp_in: shared(&["gate", "up"])?,
        gate: out("gate")?,
        up: out("up")?,
        down: [into("down")?, out("down")?],
    })
}

/// Uploads the checkpoint's tower.
pub(super) fn load_tower(vit: &DirectVit, session: &mut DagSession, store: &SafetensorsStore, d: &G4vDims) -> Result<()> {
    let layer = |i: usize| -> Reply<LayerWeights> {
        let name = |kind: &str| -> Reply<(String, u64)> {
            let (name, n) = layer_tensor(d, kind).ok_or_else(|| format!("no vision tensor {kind}"))?;
            Ok((format!("model.vision_tower.encoder.layers.{i}.{name}"), n))
        };
        let gain = |kind: &str| name(kind).and_then(|(name, n)| f32s(store, &name, n));
        let norm = |kind: &str| Ok::<_, String>(Norm { weight: gain(kind)?, bias: vec![] });
        let dense = |kind: &str, inputs: u64| {
            let (name, n) = name(kind)?;
            Projection::new(bf16s(store, &name, n)?, inputs as usize, vec![])
        };
        let h = d.hid;
        let bounds = d.clipped.then(|| bounds(i as u64, |p, b| layer_bound(store, i as u64, p, b))).transpose()?;
        Ok(LayerWeights {
            norm1: norm("in_w")?,
            qkv: [dense("q_W", h)?, dense("k_W", h)?, dense("v_W", h)?],
            out: dense("o_W", h)?,
            norm2: norm("pfin_w")?,
            up: dense("up_W", h)?,
            down: dense("down_W", d.inter)?,
            sandwich: Some(SandwichWeights { query: gain("qn_w")?, key: gain("kn_w")?, attended: gain("pa_w")?, down: gain("pf_w")?, gate: dense("gate_W", h)?, bounds }),
        })
    };
    vit.load(session, layer, None, &[])
}

/// The host's share of the image input.
pub(super) struct Encoder {
    d: G4vDims,
    positions: Vec<u16>,
    share: Share,
}

enum Share {
    /// The norms around the embedder's dense product, and its bias.
    Unified { norms: [LayerNormWeights; 3], bias: Vec<f32> },
    /// What comes before and behind the tower's layers: the patch projection, and the bias and scale
    /// that standardise a pooled row.
    Tower { patch: PackedLinear, standard: Option<[Vec<f32>; 2]> },
}

impl Encoder {
    /// The host memory [`Self::load`] keeps: the position table, and before a tower the patch projection.
    pub(super) fn stage(d: &G4vDims) -> Stage {
        let patch = if d.kind == G4vKind::Tower { PackedLinear::bytes_of(d.hid, d.row_len()) } else { 0 };
        Stage { what: "the host's share of the image input", keeps: 2 * d.npos * d.hid * 2 + patch, scratch: 0 }
    }

    pub(super) fn load(store: &SafetensorsStore, d: G4vDims) -> Reply<Self> {
        let (share, positions) = match d.kind {
            G4vKind::Unified => {
                let at = |name: &str| format!("model.vision_embedder.{name}");
                let norm = |name: &str, n: u64| -> Reply<LayerNormWeights> {
                    Ok(LayerNormWeights { w: f32s(store, &at(&format!("{name}.weight")), n)?, b: f32s(store, &at(&format!("{name}.bias")), n)?, eps: LN_EPS })
                };
                let norms = [norm("patch_ln1", d.row_len())?, norm("patch_ln2", d.hid)?, norm("pos_norm", d.hid)?];
                (Share::Unified { norms, bias: f32s(store, &at("patch_dense.bias"), d.hid)? }, at("pos_embedding"))
            }
            G4vKind::Tower => {
                let at = |name: &str| format!("model.vision_tower.{name}");
                let w = bf16_of(store, &at("patch_embedder.input_proj.weight"), d.hid * d.row_len())?;
                let patch = PackedLinear::from_bf16_bytes(&w, &vec![0; d.hid as usize * 2], d.hid as usize, d.row_len() as usize);
                let standard = d.standardize.then(|| Ok::<_, String>([f32s(store, &at("std_bias"), d.hid)?, f32s(store, &at("std_scale"), d.hid)?])).transpose()?;
                (Share::Tower { patch, standard }, at("patch_embedder.position_embedding_table"))
            }
        };
        Ok(Self { positions: bf16s(store, &positions, 2 * d.npos * d.hid)?, share, d })
    }

    /// How many of the first of `images` share what the card does for one: a run of the tower, or the
    /// products of the unified sizes. `rows`: the soft tokens a product takes.
    pub(super) fn first(&self, vit: Option<&DirectVit>, rows: usize, images: &[Arc<PreparedImage>]) -> Result<usize> {
        if let Some(vit) = vit {
            return Ok(vit.first_run(images)?.len());
        }
        Ok(within(images.iter().map(|im| im.n_tokens()), rows))
    }

    /// The soft tokens of every one of `images`: bf16 rows as wide as the decoder's padded hidden rows.
    /// Images share the tower's runs and the products' rows.
    // TODO(rusty-bends-overhaul): image i's rows are the products of its own inputs alone, whichever
    // images share its runs.
    pub(super) fn encode(&self, r: &mut Resident, e: &Embedder, images: &[&PreparedImage], lease: &Lease) -> Result<Vec<Vec<u16>>> {
        let (hid, row) = (self.d.hid as usize, self.d.row_len() as usize);
        for im in images {
            let rows = im.n_tokens();
            // a tower reads patches, the unified sizes the merged patch of a soft token
            let inputs = if self.d.kind == G4vKind::Tower { im.n_patches() } else { rows };
            if rows == 0 || rows > e.size.budget as usize || im.pixels.len() != inputs * row {
                return Err(Refused(format!("an image of {rows} soft tokens and {} values for an embedder of {}", im.pixels.len(), e.size.budget)).into());
            }
        }
        let input = match &self.share {
            Share::Unified { norms, bias } => {
                let normed: Vec<u16> = images.iter().flat_map(|im| layer_norm(&norms[0], &im.pixels)).collect();
                let mut dense = Vec::with_capacity(normed.len() / row * hid);
                for part in normed.chunks(e.size.rows() as usize * row) {
                    let sum = r.soft_dense(part, lease)?;
                    dense.extend(sum[..part.len() / row * hid].iter().zip(bias.iter().cycle()).map(|(s, b)| f32_to_bf16_rne(s + b)));
                }
                let pool = self.d.pool as usize;
                let mut at = Vec::with_capacity(dense.len());
                for im in images {
                    at.extend(merged_positions(&self.positions, self.d.npos as usize, hid, im.grid_h / pool, im.grid_w / pool)?);
                }
                let placed: Vec<u16> = layer_norm(&norms[1], &dense).iter().zip(&at).map(|(&x, &p)| f32_to_bf16_rne(bf16_to_f32(x) + bf16_to_f32(p))).collect();
                layer_norm(&norms[2], &placed)
            }
            Share::Tower { .. } => {
                let Resident { session, vit, .. } = &mut *r;
                self.tower_rows(session, vit.as_ref().ok_or("this load has no vision tower")?, images, &|| Ok(lease.before_program()?))?.concat()
            }
        };
        let normed = rms_norm(&input, hid, self.d.eps, e.proj.k as usize);
        let out = finite(in_parts(&normed, e.proj, e.size.rows(), |x| r.soft_project(x, lease))?)?;
        let mut rest = &out[..];
        Ok(images.iter().map(|im| rest.split_off(..im.n_tokens() * e.proj.n as usize).map(<[u16]>::to_vec)).collect::<Option<_>>().ok_or("fewer soft tokens than the images have")?)
    }

    /// The pooled rows of every image behind the tower's layers. `before` is asked in front of every run.
    fn tower_rows(&self, session: &mut DagSession, vit: &DirectVit, images: &[&PreparedImage], before: &dyn Fn() -> Result<()>) -> Result<Vec<Vec<u16>>> {
        let Share::Tower { patch, standard } = &self.share else { return Err("this checkpoint has no vision tower".into()) };
        for im in images {
            tower_table_holds(self.d.npos as usize, im.grid_h, im.grid_w)?;
        }
        let sizes: Vec<usize> = images.iter().map(|im| im.n_patches()).collect();
        let pool = |_, rows: &[u16]| pooled(rows, self.d.hid as usize, self.d.ppt() as usize, standard.as_ref());
        let refused = std::cell::RefCell::new(None);
        let stop = || match before() {
            Ok(()) => false,
            Err(e) => refused.replace(Some(e)).is_none(),
        };
        let done = vit.run_merged(session, &sizes, |i| self.patches(patch, images[i]).unwrap_or_else(|e| unreachable!("a checked grid: {e}")), pool, &stop)?;
        match refused.take() {
            Some(e) => Err(e),
            None => Ok(done.ok_or("the vision tower returned no rows")?),
        }
    }

    /// The rows that enter the tower's first layer, in pooling order, and their rotations.
    fn patches(&self, patch: &PackedLinear, im: &PreparedImage) -> Reply<Patches> {
        let (n, d) = (im.n_patches(), &self.d);
        let at = tower_positions(&self.positions, d.npos as usize, d.hid as usize, im.grid_h, im.grid_w, d.pool as usize)?;
        let pixels = wide(&im.pixels, d.row_len() as usize);
        let mut rows = wide(&at, d.hid as usize);
        gemm_bf16_linear(&pixels, patch, &mut rows, n, true, host_vision_threads().min(16), &|| false);
        let [cos, sin] = tower_pairs(d, im.grid_h, im.grid_w);
        Ok(Patches { rows, cos, sin, windows: vec![n] })
    }
}

/// `bf16(LayerNorm(x))` of whole rows.
fn layer_norm(ln: &LayerNormWeights, x: &[u16]) -> Vec<u16> {
    let dim = ln.w.len();
    let wide: Vec<f32> = x.iter().map(|&v| bf16_to_f32(v)).collect();
    let mut out = vec![0f32; wide.len()];
    layer_norm_rows(&wide, &mut out, ln, x.len() / dim, dim, host_vision_threads().min(16), &|| false);
    out.into_iter().map(f32_to_bf16_rne).collect()
}

/// The mean of every `ppt` consecutive rows of `hid` values, times `sqrt(hid)`, then
/// `(x - bias) scale` where the tower standardises its rows; BF16 where the reference rounds.
// TODO(rusty-bends-overhaul): row i of the result is a function of rows i ppt .. (i + 1) ppt.
fn pooled(rows: &[u16], hid: usize, ppt: usize, standard: Option<&[Vec<f32>; 2]>) -> Vec<u16> {
    let root = (hid as f32).sqrt();
    let mut out = vec![0u16; rows.len() / (hid * ppt) * hid];
    par_rows(&mut out, hid, |i, to| {
        let mut sum = vec![0f32; hid];
        for row in rows[i * hid * ppt..][..hid * ppt].chunks_exact(hid) {
            sum.iter_mut().zip(row).for_each(|(sum, &v)| *sum += bf16_to_f32(v));
        }
        for (c, (to, sum)) in to.iter_mut().zip(sum).enumerate() {
            let x = bf16_to_f32(f32_to_bf16_rne(sum / ppt as f32)) * root;
            *to = f32_to_bf16_rne(standard.map_or(x, |[bias, scale]| (x - bias[c]) * scale[c]));
        }
    });
    out
}

/// The soft tokens of `clip`, as [`Encoder::encode`] gives an image's; `eps` is the norm's.
pub(super) fn encode_clip(r: &mut Resident, e: &Embedder, eps: f32, clip: &Clip, lease: &Lease) -> Result<Vec<u16>> {
    let w = e.audio.ok_or("this load's clips go through an audio encoder")?;
    let (width, k) = (w.src[1] as usize, w.k as usize);
    if clip.tokens == 0 || clip.values.len() != clip.tokens * width {
        return Err(Refused(format!("a clip of {} soft tokens and {} values for frames of {width}", clip.tokens, clip.values.len())).into());
    }
    let normed = rms_norm(&clip.values, width, eps, k);
    finite(in_parts(&normed, w, e.size.rows(), |x| r.clip_project(x, lease))?)
}

/// The product of the rows `x` with the matrix `w`, by a program for `rows` of them.
// TODO(rusty-bends-overhaul): row i of the result is the product of row i of `x`, whichever run of the
// program it falls in, and no row is left out.
fn in_parts(x: &[u16], w: Mat, rows: u32, mut product: impl FnMut(&[u16]) -> Result<Vec<u16>>) -> Result<Vec<u16>> {
    let (k, n) = (w.k as usize, w.n as usize);
    let mut out = Vec::with_capacity(x.len() / k * n);
    for part in x.chunks(rows as usize * k) {
        out.extend_from_slice(product(part)?.get(..part.len() / k * n).ok_or("a product shorter than its rows")?);
    }
    Ok(out)
}

/// How many of the first inputs of `sizes` rows a program for `rows` takes at once, one at least.
// TODO(rusty-bends-overhaul): never 0 while there is an input, and more than one only if they fit.
fn within(sizes: impl Iterator<Item = usize>, rows: usize) -> usize {
    let mut sum = 0usize;
    sizes.enumerate().take_while(|&(i, n)| { sum = sum.saturating_add(n); i == 0 || sum <= rows }).count()
}

/// (An input without finite rows is its own request's fault: the card is well.)
pub(super) fn finite(rows: Vec<u16>) -> Result<Vec<u16>> {
    if rows.iter().any(|v| v & 0x7f80 == 0x7f80) {
        return Err(Refused("the image and audio embedder produced a value that is not finite".into()).into());
    }
    Ok(rows)
}

/// `bf16(x rsqrt(mean(x^2) + eps))` of each row of `width`, at a pitch of `pitch`, zero between.
fn rms_norm(x: &[u16], width: usize, eps: f32, pitch: usize) -> Vec<u16> {
    let mut out = vec![0u16; x.len() / width * pitch];
    par_rows(&mut out, pitch, |i, dst| {
        let row = &x[i * width..][..width];
        let mean = row.iter().map(|&v| f64::from(bf16_to_f32(v)).powi(2)).sum::<f64>() / width as f64;
        let r = 1.0 / (mean + f64::from(eps)).sqrt();
        for (y, &v) in dst.iter_mut().zip(row) {
            *y = f32_to_bf16_rne((f64::from(bf16_to_f32(v)) * r) as f32);
        }
    });
    out
}

/// The images and clips of a request: the rows `(first, count)` each takes in the prompt, in order,
/// and their soft tokens (absent for one whose rows all came from a kept prompt).
#[derive(Default)]
pub(super) struct Placed {
    pub(super) spans: Vec<(usize, usize)>,
    pub(super) rows: Vec<Option<Arc<Vec<u16>>>>,
    /// The spans whose rows attend each other both ways, so that a tile holds one whole: the images'
    /// on a model with [`crate::engine::gemma4::G4Dims::image_blocks`].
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
    /// The tile's tokens. The rows of `spans` hold none of their own: they are `pad`, which is what
    /// the per-layer inputs read for them, like the rows behind the prompt.
    // TODO(rusty-bends-overhaul): row p of the tile is prompt token start + p, or pad inside a span
    // and from `end` on.
    pub(super) fn words(&self, ids: &[u32], spans: &[(usize, usize)], pad: u32) -> Vec<u32> {
        let mut words = ids[self.start..self.end].to_vec();
        words.resize(TILE as usize, pad);
        for [row, _, _, n] in self.parts(spans) {
            words[row..row + n].fill(pad);
        }
        words
    }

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
    use crate::engine::direct_prefix::{position_at, stop_row};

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
    fn a_video_prompt_stops_once_for_every_kept_position() {
        let grid = INTERVAL as usize;
        // frames of 66 rows with 7 rows of text before each
        let blocks: Vec<_> = (0..40).map(|i| (12 + 73 * i, 66)).collect();
        let cold = cuts(0, 2950, 8192, &blocks);
        let reached: Vec<_> = cold.iter().map(|c| position_at(c.end, &blocks, grid)).filter(|p| p.is_multiple_of(grid)).collect();
        assert_eq!(reached, [1024, 2048]);
        for p in reached {
            let row = stop_row(p, &blocks);
            assert!(row <= p && p - row < 66);
            // from there the tiles are those of a cold read
            let rest: Vec<_> = cold.iter().copied().filter(|c| c.end > row).collect();
            assert_eq!(cuts(row, 2950, 8192, &blocks), rest);
        }
        assert_eq!((stop_row(1024, &[]), position_at(1024, &[], grid), position_at(1000, &[], grid)), (1024, 1024, 1000));
        assert_eq!((stop_row(1024, &[(1024, 66)]), stop_row(1024, &[(958, 66)])), (1024, 1024));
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
    fn rows_without_a_token_read_the_pad_tokens_per_layer_input() {
        let ids: Vec<u32> = (1000..1700).collect();
        let spans = [(3, 2), (510, 6), (600, 40)];
        let w = cut(512, 700, 4096, &[]).words(&ids, &spans, 7);
        let want = |p: usize| if p < 4 || (88..128).contains(&p) || p >= 188 { 7 } else { 1512 + p as u32 };
        assert_eq!(w, (0..TILE as usize).map(want).collect::<Vec<_>>());
        let first = cut(0, 700, 4096, &[]).words(&ids, &spans, 7);
        assert_eq!((&first[..6], &first[508..]), (&[1000, 1001, 1002, 7, 7, 1005][..], &[1508, 1509, 7, 7][..]));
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
    fn rows_of_several_images_share_a_program_and_stay_in_order() {
        assert_eq!([&[66usize, 66, 66][..], &[600, 1], &[256, 256, 1], &[]].map(|n| within(n.iter().copied(), 512)), [3, 1, 2, 0]);
        let span = g2cf_exec::arena::Arena::hbm(0x1001_6000_8000_0000, 4096).unwrap().backing();
        let of = |n| Mat { span, n, k: 2, src: [n, 2], fp8: false };
        for rows in [1usize, 3, 4, 5, 8, 9] {
            let x: Vec<u16> = (0..2 * rows as u16).collect();
            let mut runs = vec![];
            // (a program answers for every row it holds)
            let got = in_parts(&x, of(3), 4, |x| {
                runs.push(x.len() / 2);
                let mut out: Vec<u16> = x.chunks(2).flat_map(|r| [r[0], r[1], r[0] + r[1]]).collect();
                out.resize(4 * 3, 9999);
                Ok(out)
            });
            assert_eq!(got.unwrap(), x.chunks(2).flat_map(|r| [r[0], r[1], r[0] + r[1]]).collect::<Vec<_>>());
            assert_eq!(runs.len(), rows.div_ceil(4));
        }
        assert!(in_parts(&[1; 8], of(3), 4, |_| Ok(vec![0; 3])).is_err());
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
        let clip = crate::engine::gemma4::audio::clip_from_wav(&d, &budget, &std::fs::read(path("GAUDIUM_G4A_CLIP")).unwrap()).unwrap();
        let clip = Clip { tokens: clip.tokens, values: clip.mel.into_iter().map(f32_to_bf16_rne).collect() };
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
    fn rows_are_pooled_by_soft_token_and_then_standardised() {
        // two soft tokens of three rows of four values: means 2 and 20, times sqrt(4)
        let rows: Vec<u16> = [1.0f32, 2.0, 3.0, 10.0, 20.0, 30.0].iter().flat_map(|&v| [f32_to_bf16_rne(v); 4]).collect();
        let f = |v: Vec<u16>| v.into_iter().map(bf16_to_f32).collect::<Vec<_>>();
        assert_eq!(f(pooled(&rows, 4, 3, None)), [[4.0; 4], [40.0; 4]].concat());
        let standard = [vec![0.0, 1.0, 2.0, 3.0], vec![1.0, 2.0, 0.5, 4.0]];
        assert_eq!(f(pooled(&rows, 4, 3, Some(&standard))), [4.0, 6.0, 1.0, 4.0, 40.0, 78.0, 19.0, 148.0]);
    }

    /// The tower on the card and the host's share against the rows of
    /// `tests/data/vision/gemma4/make_gemma4_refs.py`, the embedder's matrix on the host. Needs
    /// `GAUDIUM_VIT_MODEL`, `GAUDIUM_VIT_REFS` (its output directory), `GAUDIUM_KERNELS`,
    /// `GAUDIUM_H6` and the card.
    #[test]
    #[ignore = "needs the card"]
    fn card_tower_matches_a_reference() {
        use crate::engine::direct_vit::card_tests::{cosines, on_card, path};
        use crate::vision::{preprocess::prepare_image, RgbImage};
        let (model, refs, kernels) = (path("GAUDIUM_VIT_MODEL"), path("GAUDIUM_VIT_REFS"), path("GAUDIUM_KERNELS"));
        let mut cfg = crate::engine::EngineConfig::new(model.clone(), kernels.clone());
        cfg.vision_max_patches = 2520;
        let geo = G4vGeo::plan(&cfg).unwrap().unwrap();
        let (d, tower) = (geo.d.clone(), tower(&geo).unwrap().unwrap());
        let store = SafetensorsStore::open(&model).unwrap();
        let (k, n) = (d.hid as usize, crate::engine::model_spec(&model).unwrap().hidden as usize);
        let w = bf16_of(&store, "model.embed_vision.embedding_projection.weight", (k * n) as u64).unwrap();
        let project = PackedLinear::from_bf16_bytes(&w, &vec![0; n * 2], n, k);
        let encoder = Encoder::load(&store, d.clone()).unwrap();
        let mut images: Vec<_> = std::fs::read_dir(&refs).unwrap().map(|f| f.unwrap().path()).filter(|f| f.extension().is_some_and(|e| e == "ppm")).collect();
        images.sort();
        assert!(!images.is_empty(), "no reference image");
        let (mut worst, mut alone) = (1f64, vec![]);
        on_card(&model, std::slice::from_ref(&tower), |session, live| {
            let before = session.free_command_pages();
            let vit = DirectVit::open(session, &kernels, tower.clone()).unwrap();
            eprintln!("{} command pages", before - session.free_command_pages());
            load_tower(&vit, session, &store, &d).unwrap();
            live.set_phase("prefill", "encoding images");
            for file in &images {
                let im = prepare_image(&RgbImage::load_ppm(file).unwrap(), &geo.spec).unwrap();
                let mut runs = (0..2).map(|_| {
                    let t0 = std::time::Instant::now();
                    let rows = encoder.tower_rows(session, &vit, &[&im], &|| Ok(())).unwrap().remove(0);
                    let (all, Share::Tower { patch, .. }) = (t0.elapsed(), &encoder.share) else { panic!("no tower") };
                    let t0 = std::time::Instant::now();
                    encoder.patches(patch, &im).unwrap();
                    eprintln!("{} patches in {:.1} ms, of which the host's rows for the first layer {:.1}", im.n_patches(), all.as_secs_f64() * 1e3, t0.elapsed().as_secs_f64() * 1e3);
                    rows
                });
                let (first, again) = (runs.next().unwrap(), runs.next().unwrap());
                assert!(first == again, "two runs of one image differ");
                let normed: Vec<f32> = rms_norm(&first, k, d.eps, k).into_iter().map(bf16_to_f32).collect();
                let mut out = vec![0f32; im.n_tokens() * n];
                gemm_bf16_linear(&normed, &project, &mut out, im.n_tokens(), true, host_vision_threads().min(16), &|| false);
                let got: Vec<u16> = out.into_iter().map(f32_to_bf16_rne).collect();
                let want: Vec<u16> = std::fs::read(file.with_extension("soft.bf16")).unwrap().chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
                let c = cosines(&got, &want, n);
                eprintln!("{}: {} soft tokens, cosine mean {:.6} lowest {:.6}", file.display(), im.n_tokens(), c[0], c[1]);
                std::fs::write(file.with_extension("got.bf16"), got.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                worst = worst.min(c[0]);
                alone.push((im, first));
            }
            // small ones that share runs, in both orders, have the rows they have alone
            for _ in 0..2 {
                alone.reverse();
                let of: Vec<&PreparedImage> = alone.iter().flat_map(|(im, _)| [im; 3]).collect();
                let t0 = std::time::Instant::now();
                let rows = encoder.tower_rows(session, &vit, &of, &|| Ok(())).unwrap();
                eprintln!("{} images together in {:.1} ms", of.len(), t0.elapsed().as_secs_f64() * 1e3);
                assert!(rows.iter().zip(alone.iter().flat_map(|(_, rows)| [rows; 3])).all(|(got, want)| got == want), "an image's rows depend on what shares its run");
            }
            vit.release(session);
        });
        assert!(worst > 0.99, "{worst}");
    }

    #[test]
    fn projections_of_the_same_rows_share_a_range() {
        // every bound its own number
        let order = |p: &str, b: &str| -> f32 {
            let p = ["q", "k", "v", "o", "gate", "up", "down"].iter().position(|&n| n == p).unwrap() as f32;
            let rows = if b.starts_with('i') { [0.0, 0.0, 0.0, 3.0, 4.0, 4.0, 6.0][p as usize] } else { 10.0 + p };
            if b.ends_with("min") { -rows - 1.0 } else { rows + 1.0 }
        };
        let b = bounds(3, |p, b| Ok(f32_to_bf16_rne(order(p, b)))).unwrap();
        let pair = |v: f32| [-v, v];
        assert_eq!((b.heads_in, b.heads, b.out), (pair(1.0), [11.0, 12.0, 13.0].map(pair), [4.0, 14.0].map(pair)));
        assert_eq!((b.mlp_in, b.gate, b.up, b.down), (pair(5.0), pair(15.0), pair(16.0), [7.0, 17.0].map(pair)));
        let e = bounds(3, |p, b| Ok(f32_to_bf16_rne(order(p, b) * if p == "k" { 2.0 } else { 1.0 }))).unwrap_err();
        assert!(e.contains("layer 3") && e.contains("q and k"), "{e}");
    }

    #[test]
    fn an_image_wider_than_a_tile_is_refused() {
        let one = |kind, samples| sizes(&super::super::tests::geo(kind, 280), samples);
        assert_eq!(one(G4vKind::Unified, Some(640)).unwrap(), Soft { budget: 280, values: Some(6912), hid: 3840, samples: Some(640) });
        assert_eq!(one(G4vKind::Tower, None).unwrap(), Soft { budget: 280, values: None, hid: 1152, samples: None });
        assert!(sizes(&super::super::tests::geo(G4vKind::Unified, 1120), None).unwrap_err().contains("--vision-max-patches"));
    }
}

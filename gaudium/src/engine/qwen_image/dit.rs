//! Qwen3-VL hidden rows followed by the single-stream flow transformer.
//! A separate prefix pass at time zero makes the KV lifetime explicit.
use super::*;
use crate::{
    engine::direct_vit::rows::par_rows,
    fp8::bf16_to_f32,
    sampler::{elem_hash, row_key, u01},
    vision::{
        host_vit::{apply_gelu_inplace, attention_rows, layer_norm_rows, LayerNormWeights},
        mrope::{self, PromptLayout},
    },
};
use std::f32::consts::TAU;

pub(super) fn noise(seed: u64, n: usize) -> Vec<f32> {
    let key = row_key(seed as u32, (seed >> 32) as u32, 0);
    let mut out = Vec::with_capacity(n);
    for i in (0..n).step_by(2) {
        let r = (-2. * u01(elem_hash(key, i as u32)).ln()).sqrt();
        let (s, c) = (TAU * u01(elem_hash(key, i as u32 + 1))).sin_cos();
        out.extend([r * c, r * s]);
    }
    out.truncate(n);
    out
}

pub(super) fn rms(x: &mut [f32], scale: &[f32], eps: f32, offset: f32) -> Result<()> {
    par_rows(x, scale.len(), |_, row| {
        let inv = (row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32 + eps)
            .sqrt()
            .recip();
        for (v, s) in row.iter_mut().zip(scale) {
            *v *= inv * (s + offset)
        }
    }).map_err(Into::into)
}
pub(super) fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}

pub(super) struct Kv {
    pub rows: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}
pub(super) struct Prefix {
    pub kv: Vec<Kv>,
    pub frame: usize,
}
pub(super) struct Prompt {
    pub ids: Vec<i32>,
    layout: PromptLayout,
}

impl Prompt {
    pub fn new(model: &Model, r: &Request) -> Result<Self> {
        let tok = &model.tokenizer;
        let v = &model.config.vision;
        let mut ids = tok.encode(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n",
            true,
        );
        let mut grids = vec![];
        for img in &r.images {
            ids.push(v.vision_start_id);
            ids.extend(std::iter::repeat_n(
                v.image_token_id,
                img.patches.n_tokens(),
            ));
            ids.push(v.vision_end_id);
            grids.push((img.patches.grid_h, img.patches.grid_w));
        }
        if r.rgba {
            ids.extend(tok.encode(
                "Create an RGBA image with a transparent background. ",
                false,
            ));
        }
        ids.extend(tok.encode(&r.prompt, false));
        ids.extend(tok.encode("<|im_end|>\n<|im_start|>assistant\n", true));
        if ids.len() > model.config.text.stated_ctx.unwrap_or(0) as usize
            || ids
                .iter()
                .any(|&id| id < 0 || id as u64 >= model.config.text.vocab)
        {
            return Err("image prompt outside encoder vocabulary or context".into());
        }
        let layout = mrope::layout_prompt(&ids, &grids, v)?;
        Ok(Self { ids, layout })
    }

    // TODO(rusty-bends-overhaul): request memory covers every layer's two prefix arrays, the largest live activation pass and staging.
    pub fn host_bytes(&self, layers: usize, r: &Request) -> Result<u64> {
        let prefix = self.ids.len() - self.layout.image_tokens()
            + r.images
                .iter()
                .map(|i| i.w * i.h / (SCALE * SCALE))
                .sum::<usize>();
        direct_flow::check_keys(prefix + r.tokens())?;
        let pixels = r
            .images
            .iter()
            .map(|i| i.w * i.h)
            .chain([r.width * r.height])
            .max()
            .unwrap();
        let kv = 2 * prefix * D * layers;
        let rows = self.ids.len().max(prefix).max(r.tokens());
        let scratch = (rows * D * 20).max(pixels * 144 * 6);
        let refs = r
            .images
            .iter()
            .map(|i| i.rgba.len() + i.patches.pixels.len())
            .sum::<usize>();
        u64::try_from(kv + scratch + refs)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "image host budget overflow".into())
    }

    pub fn encode(&self, dev: &mut Device, r: &Request, visual: &[Vec<u16>]) -> Result<Prefix> {
        let model = dev.model;
        let c = &model.config;
        let w = &model.weights;
        let emb = w.bytes("model.language_model.embed_tokens.weight")?;
        let mut x = Vec::with_capacity(self.ids.len() * D);
        for &id in &self.ids {
            x.extend(weights::bf16(&emb[id as usize * D * 2..][..D * 2]).map(bf16_to_f32))
        }
        let inject = |x: &mut [f32], tap: usize| {
            for (span, features) in self.layout.spans.iter().zip(visual) {
                let stride = (c.vision.deepstack.len() + 1) * D;
                for (to, row) in x[span.start * D..span.end() * D]
                    .chunks_mut(D)
                    .zip(features.chunks_exact(stride))
                {
                    for (dst, &src) in to.iter_mut().zip(&row[tap * D..]) {
                        if tap == 0 {
                            *dst = bf16_to_f32(src)
                        } else {
                            *dst += bf16_to_f32(src)
                        }
                    }
                }
            }
        };
        inject(&mut x, 0);
        let causal: Vec<_> = (1..=self.ids.len()).collect();
        let angles = Angles::text(c, &self.layout)?;
        for i in 0..c.text.n_layers as usize {
            dev.check()?;
            let prefix = format!("model.language_model.layers.{i}");
            let mut a = x.clone();
            rms(
                &mut a,
                &w.vector(&format!("{prefix}.input_layernorm.weight"))?,
                c.text.rms_eps as f32,
                0.,
            )?;
            let name = format!("{prefix}.self_attn");
            let mut q = dev.linear(&format!("{name}.q_proj"), &a)?;
            let mut k = dev.linear(&format!("{name}.k_proj"), &a)?;
            let v = dev.linear(&format!("{name}.v_proj"), &a)?;
            rms(
                &mut q,
                &w.vector(&format!("{name}.q_norm.weight"))?,
                c.text.rms_eps as f32,
                0.,
            )?;
            rms(
                &mut k,
                &w.vector(&format!("{name}.k_norm.weight"))?,
                c.text.rms_eps as f32,
                0.,
            )?;
            let (out, _) = attend(dev.cancelled, &angles, q, k, v, Some(&causal), None)?;
            let out = dev.linear(&format!("{name}.o_proj"), &out)?;
            residual(&mut x, &out, None)?;
            a.copy_from_slice(&x);
            rms(
                &mut a,
                &w.vector(&format!("{prefix}.post_attention_layernorm.weight"))?,
                c.text.rms_eps as f32,
                0.,
            )?;
            let out = mlp(
                dev,
                &format!("{prefix}.mlp"),
                &a,
                ["gate_proj", "up_proj", "down_proj"],
            )?;
            residual(&mut x, &out, None)?;
            if i < c.vision.deepstack.len() {
                inject(&mut x, i + 1)
            }
            dev.owner
                .live
                .set_notes(format!("Qwen3-VL layer {}/{}", i + 1, c.text.n_layers));
        }
        rms(
            &mut x,
            &w.vector("model.language_model.norm.weight")?,
            c.text.rms_eps as f32,
            0.,
        )?;
        // The fixed prefix includes the system rows and replaces only visual rows.
        let mut text = x;
        rms(&mut text, &w.vector("txt_in.text_norm.weight")?, 1e-6, 1.)?;
        let mut text = dev.linear("txt_in.in_layer", &text)?;
        apply_gelu_inplace(&mut text, true, threads(), dev.cancelled)?;
        let text = dev.linear("txt_in.out_layer", &text)?;
        let mut rows = vec![];
        let mut positions = vec![];
        let mut visible = vec![];
        let mut at = 0;
        let mut frame = 0;
        let append = |at: usize,
                      end: usize,
                      rows: &mut Vec<f32>,
                      positions: &mut Vec<[i32; 3]>,
                      visible: &mut Vec<usize>,
                      frame: &mut usize| {
            rows.extend_from_slice(&text[at * D..end * D]);
            for _ in at..end {
                positions.push([*frame as i32; 3]);
                *frame += 1;
                visible.push(positions.len());
            }
        };
        for (span, img) in self.layout.spans.iter().zip(&r.images) {
            append(
                at,
                span.start,
                &mut rows,
                &mut positions,
                &mut visible,
                &mut frame,
            );
            let latent = vae::encode(dev, img)?;
            rows.extend(dev.linear("img_in", &latent)?);
            positions.extend(grid(frame, img.w / SCALE, img.h / SCALE));
            visible.resize(positions.len(), positions.len());
            frame += img.w.max(img.h) / SCALE;
            at = span.end();
        }
        append(
            at,
            self.ids.len(),
            &mut rows,
            &mut positions,
            &mut visible,
            &mut frame,
        );
        let angles = Angles::image(&positions);
        if dev.flow.is_some() {
            let kv = dev.condition(&rows, &angles, &visible)?;
            return Ok(Prefix { kv, frame });
        }
        let (_, mods) = modulate(dev, 0.)?;
        let mut kv = Vec::with_capacity(c.layers);
        for i in 0..c.layers {
            dev.owner
                .live
                .set_notes(format!("conditioning layer {}/{}", i + 1, c.layers));
            kv.push(block(
                dev,
                i,
                &mut rows,
                &angles,
                &mods,
                Some(&visible),
                None,
            )?);
        }
        Ok(Prefix { kv, frame })
    }
}

pub(super) fn grid(frame: usize, w: usize, h: usize) -> Vec<[i32; 3]> {
    (0..w * h)
        .map(|i| {
            [
                frame as i32,
                (i / w) as i32 - (h / 2) as i32,
                (i % w) as i32 - (w / 2) as i32,
            ]
        })
        .collect()
}

pub(super) struct Angles {
    pub pairs: Vec<(f32, f32)>,
    pub split: bool,
}
impl Angles {
    fn text(c: &Config, layout: &PromptLayout) -> Result<Self> {
        let (cos, sin) = c.text.own_rope().rows(
            0,
            layout.prompt_len(),
            |j| mrope::mrope_section_of(j, c.vision.mrope_section),
            |i, s| layout.position(i, s),
        )?;
        let pairs = (0..layout.prompt_len() * DH / 2)
            .map(|i| {
                let j = i % (DH / 2);
                let at = i / (DH / 2) * DH + j % 2 * 64 + j / 2;
                (-sin[at], cos[at])
            })
            .collect();
        Ok(Self { pairs, split: true })
    }
    pub fn image(pos: &[[i32; 3]]) -> Self {
        let mut pairs = Vec::with_capacity(pos.len() * DH / 2);
        for p in pos {
            for (&v, n) in p.iter().zip([8, 28, 28]) {
                for j in 0..n {
                    pairs.push((v as f32 * 10000f32.powf(-(j as f32) / n as f32)).sin_cos())
                }
            }
        }
        Self {
            pairs,
            split: false,
        }
    }
    fn rotate(&self, x: &mut [f32], heads: usize) -> Result<()> {
        par_rows(x, heads * DH, |i, row| {
            for head in row.chunks_mut(DH) {
                for (j, &(s, c)) in self.pairs[i * DH / 2..][..DH / 2].iter().enumerate() {
                    let (a, b) = if self.split {
                        (j, j + DH / 2)
                    } else {
                        (2 * j, 2 * j + 1)
                    };
                    (head[a], head[b]) = (head[a] * c - head[b] * s, head[a] * s + head[b] * c);
                }
            }
        }).map_err(Into::into)
    }
}

fn heads(x: &[f32], n: usize, h: usize, prefix: &[f32]) -> Result<Vec<f32>> {
    let len = prefix.len() / h;
    let mut out = vec![0.; prefix.len() + x.len()];
    par_rows(&mut out, len + n * DH, |head, row| {
        row[..len].copy_from_slice(&prefix[head * len..][..len]);
        for (dst, src) in row[len..].chunks_mut(DH).zip(x.chunks_exact(h * DH)) {
            dst.copy_from_slice(&src[head * DH..][..DH])
        }
    })?;
    Ok(out)
}

fn attend(
    cancelled: &(dyn Fn() -> bool + Sync),
    angles: &Angles,
    mut q: Vec<f32>,
    mut k: Vec<f32>,
    v: Vec<f32>,
    visible: Option<&[usize]>,
    prefix: Option<&Kv>,
) -> Result<(Vec<f32>, Kv)> {
    let n = q.len() / D;
    let h = k.len() / n / DH;
    angles.rotate(&mut q, D / DH)?;
    angles.rotate(&mut k, h)?;
    let inv = (DH as f32).sqrt().recip();
    q.iter_mut().for_each(|x| *x *= inv);
    let queries = heads(&q, n, D / DH, &[])?;
    let k = heads(&k, n, h, prefix.map_or(&[], |p| p.k.as_slice()))?;
    let v = heads(&v, n, h, prefix.map_or(&[], |p| p.v.as_slice()))?;
    attention_rows(
        &queries,
        &k,
        &v,
        &mut q,
        n,
        D / DH,
        DH,
        h,
        k.len() / h / DH,
        visible,
        threads(),
        cancelled,
    )?;
    Ok((
        q,
        Kv {
            rows: k.len() / h / DH,
            k,
            v,
        },
    ))
}

fn residual(x: &mut [f32], y: &[f32], gate: Option<&[f32]>) -> Result<()> {
    par_rows(x, D, |i, row| {
        for (j, v) in row.iter_mut().enumerate() {
            *v += y[i * D + j] * gate.map_or(1., |g| g[j])
        }
    }).map_err(Into::into)
}

fn mlp(dev: &mut Device, p: &str, x: &[f32], [gate, up, down]: [&str; 3]) -> Result<Vec<f32>> {
    let mut a = dev.linear(&format!("{p}.{gate}"), x)?;
    let b = dev.linear(&format!("{p}.{up}"), x)?;
    par_rows(&mut a, FF, |i, row| {
        for (v, &u) in row.iter_mut().zip(&b[i * FF..]) {
            *v = silu(*v) * u
        }
    })?;
    dev.linear(&format!("{p}.{down}"), &a)
}

pub(super) fn time_features(t: f32) -> [f32; 256] {
    let mut time = [0.; 256];
    for j in 0..128 {
        (time[j + 128], time[j]) = (1000. * t * 10000f32.powf(-(j as f32) / 128.)).sin_cos();
    }
    time
}
fn modulate(dev: &mut Device, t: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    let mut a = dev.linear(
        "time_text_embed.timestep_embedder.linear_1",
        &time_features(t),
    )?;
    a.iter_mut().for_each(|x| *x = silu(*x));
    let mut b = dev.linear("time_text_embed.timestep_embedder.linear_2", &a)?;
    b.iter_mut().for_each(|x| *x = silu(*x));
    let mut mods = dev.linear("modulation.1", &b)?;
    for gate in [1, 3] {
        mods[gate * D..][..D].iter_mut().for_each(|x| *x = x.tanh());
    }
    Ok((b, mods))
}

/// The two modulated residual branches use LayerNorm without a learned
/// affine transform. The shared time projection contributes the gain.
fn host_adaptive(x: &[f32], scale: &[f32], cancelled: &(dyn Fn() -> bool + Sync)) -> Result<Vec<f32>> {
    let ln = LayerNormWeights {
        w: scale.iter().map(|x| 1. + x).collect(),
        b: vec![0.; D],
        eps: 1e-6,
    };
    let mut out = vec![0.; x.len()];
    layer_norm_rows(x, &mut out, &ln, x.len() / D, D, threads(), cancelled)?;
    Ok(out)
}

fn block(
    dev: &mut Device,
    i: usize,
    x: &mut [f32],
    angles: &Angles,
    mods: &[f32],
    visible: Option<&[usize]>,
    prefix: Option<&Kv>,
) -> Result<Kv> {
    dev.check()?;
    let p = format!("transformer_blocks.{i}");
    let w = &dev.model.weights;
    let a = host_adaptive(x, &mods[..D], dev.cancelled)?;
    let mut q = dev.linear(&format!("{p}.attn.to_q"), &a)?;
    let mut k = dev.linear(&format!("{p}.attn.to_k"), &a)?;
    let v = dev.linear(&format!("{p}.attn.to_v"), &a)?;
    let (out, kv) = {
        rms(
            &mut q,
            &w.vector(&format!("{p}.attn.norm_q.weight"))?,
            1e-6,
            0.,
        )?;
        rms(
            &mut k,
            &w.vector(&format!("{p}.attn.norm_k.weight"))?,
            1e-6,
            0.,
        )?;
        attend(dev.cancelled, angles, q, k, v, visible, prefix)?
    };
    let out = dev.linear(&format!("{p}.attn.to_out.0"), &out)?;
    residual(x, &out, Some(&mods[D..2 * D]))?;
    let a = host_adaptive(x, &mods[2 * D..3 * D], dev.cancelled)?;
    let out = mlp(
        dev,
        &format!("{p}.img_mlp"),
        &a,
        ["gate_layer", "proj", "out"],
    )?;
    residual(x, &out, Some(&mods[3 * D..]))?;
    Ok(kv)
}

impl Prefix {
    pub fn velocity(
        &self,
        dev: &mut Device,
        r: &Request,
        latent: &[f32],
        t: f32,
        mut observation: Option<&mut Vec<u8>>,
    ) -> Result<Vec<f32>> {
        let (time, mods) = modulate(dev, t)?;
        let mut x = dev.linear("img_in", latent)?;
        let angles = Angles::image(&grid(self.frame, r.width / SCALE, r.height / SCALE));
        for (i, kv) in self.kv.iter().enumerate() {
            block(dev, i, &mut x, &angles, &mods, None, Some(kv))?;
            if let Some(buf) = observation.as_mut() {
                buf.extend(
                    x[..D]
                        .iter()
                        .flat_map(|&v| crate::fp8::f32_to_bf16_rne(v).to_le_bytes()),
                );
            }
        }
        let scale = dev.linear("norm_out.linear", &time)?;
        let x = host_adaptive(&x, &scale, dev.cancelled)?;
        dev.linear("proj_out", &x)
    }
}

#[test]
fn cached_attention_and_seed() {
    let request = Request::new("ink".into(), "16x16", 1, None, false).unwrap();
    let p = Prompt {
        ids: vec![1; 8],
        layout: PromptLayout {
            pos3: vec![[0; 3]; 8],
            spans: vec![],
            delta: 0,
        },
    };
    assert_eq!(
        p.host_bytes(32, &request).unwrap() - p.host_bytes(31, &request).unwrap(),
        (2 * 8 * D * 4) as u64
    );
    let mut out = [0.; 6];
    attention_rows(
        &[0.; 6],
        &[0.; 4],
        &[2., 4., 6., 8.],
        &mut out,
        3,
        2,
        1,
        1,
        4,
        Some(&[1, 3, 3]),
        1,
        &|| false,
    ).unwrap();
    assert_eq!(out, [2., 2., 4., 4., 4., 4.]);
    assert_eq!(noise(5, 16), noise(5, 16));
    assert_ne!(noise(6, 16), noise(5, 16));
}

#[test]
fn reference_prefix_split_matches_joint_mask_exactly() {
    let mut x = vec![3.; D];
    assert_eq!(host_adaptive(&x, &vec![1.; D], &|| false).unwrap(), vec![0.; D]);
    residual(&mut x, &vec![2.; D], Some(&vec![-0.5; D])).unwrap();
    assert_eq!(x, vec![2.; D]);
    let pos = [[0; 3], [1; 3], [2; 3], [3; 3]];
    let eval = |range: std::ops::Range<usize>, ends: Option<&[usize]>, prefix: Option<&Kv>| {
        let n = range.len();
        let a = Angles::image(&pos[range.clone()]);
        let v = range
            .flat_map(|i| std::iter::repeat_n((2 * i) as f32, D))
            .collect();
        attend(
            &|| false,
            &a,
            vec![0.; D * n],
            vec![1.; D * n],
            v,
            ends,
            prefix,
        ).unwrap()
    };
    let (joint, _) = eval(0..4, Some(&[1, 3, 3, 4]), None);
    let (mut split, prefix) = eval(0..3, Some(&[1, 3, 3]), None);
    split.extend(eval(3..4, None, Some(&prefix)).0);
    assert_eq!(joint, split);
    assert_eq!(joint[3 * D], 3.);
}

#[test]
fn edit_admission_uses_every_resized_grid() {
    let v = crate::vision::test_util::qwen38_vision_spec();
    let mut request = Request::new("edit".into(), "512x512", 42, None, false).unwrap();
    let mut ids = vec![];
    let mut grids = vec![];
    let mut pixels = 0;
    for (iw, ih, w, h) in [
        (256, 256, 512, 512),
        (320, 180, 672, 384),
        (900, 1600, 384, 672),
    ] {
        let rgb = preprocess::RgbImage::from_raw(iw, ih, vec![0; iw * ih * 3]).unwrap();
        let reference = request
            .prepare_reference(&v, b"fixture", rgb, Some(vec![0; iw * ih]))
            .unwrap();
        let p = &reference.patches;
        assert_eq!((reference.w, reference.h), (w, h));
        assert_eq!((p.grid_w, p.grid_h), (w / 16, h / 16));
        assert_eq!(p.n_tokens(), w * h / 1024);
        assert_eq!(reference.rgba.len(), 4 * w * h);
        assert!(reference.rgba.iter().all(|&a| a == -1.));
        assert!(p.pixels.iter().all(|&x| x == 0x3f80)); // opaque white for vision
        ids.push(v.vision_start_id);
        ids.extend(std::iter::repeat_n(v.image_token_id, p.n_tokens()));
        grids.push((p.grid_h, p.grid_w));
        pixels += w * h;
        request.images.push(reference);
    }
    let layout = mrope::layout_prompt(&ids, &grids, &v).unwrap();
    let prompt = Prompt { ids, layout };
    // Three non-image tokens and one latent per 16x16 patch of each resized image.
    let prefix = 3 + pixels / 256;
    let kv = 2 * prefix * D * 32;
    let scratch = (prefix * D * 20).max(512 * 512 * 144 * 6);
    let buffers = pixels * (4 + 3 * 2);
    assert_eq!(
        prompt.host_bytes(32, &request).unwrap(),
        ((kv + scratch + buffers) * 4) as u64
    );
}

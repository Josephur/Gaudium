//! Still-image RGBA codec. Spatial kernels are projected from bounded NHWC
//! patches in the stored [output,input,y,x] order. No temporal history exists
//! on frame zero.
use super::*;
use crate::engine::direct_vit::rows::par_rows;
use crate::vision::host_vit::tiled_attention;

enum Op {
    Save,
    Conv(usize, usize, usize),
    Residual(usize, usize),
    Attention(usize),
    Up(usize, bool),
    Down(usize, bool),
    AddSkip,
    Finish(usize),
}

fn program(up: bool) -> Vec<(String, Op)> {
    use Op::*;
    let (side, dir, dims, count) = if up {
        ("decoder", "up", [1152, 1152, 576, 288, 144], 3)
    } else {
        ("encoder", "down", [96, 192, 384, 768, 768], 2)
    };
    let mut ops = vec![];
    let mut c = dims[0];
    if up {
        ops.push(("post_quant_conv".into(), Conv(Z, Z, 1)))
    }
    ops.push((
        format!("{side}.conv_in"),
        Conv(if up { Z } else { 4 }, c, 3),
    ));
    for stage in 0..=dims.len() {
        if stage == if up { 0 } else { dims.len() } {
            let prefix = format!("{side}.mid_block");
            ops.push((format!("{prefix}.resnets.0"), Residual(c, c)));
            ops.push((format!("{prefix}.attentions.0"), Attention(c)));
            ops.push((format!("{prefix}.resnets.1"), Residual(c, c)));
            continue;
        }
        let i = stage - usize::from(up);
        let prefix = format!("{side}.{dir}_blocks.{i}");
        if !up || i + 1 < dims.len() {
            ops.push((prefix.clone(), Save));
        }
        for j in 0..count {
            ops.push((format!("{prefix}.resnets.{j}"), Residual(c, dims[i])));
            c = dims[i];
        }
        if i + 1 < dims.len() {
            ops.push((
                format!("{prefix}.{dir}sampler.resample.1"),
                // The validated temporal downsampling schedule is [false, true, true, true].
                if up { Up(c, i < 3) } else { Down(c, i > 0) },
            ))
        } else if !up {
            ops.push((prefix, AddSkip));
        }
    }
    ops.push((format!("{side}.norm_out"), Finish(c)));
    ops.push((
        format!("{side}.conv_out"),
        Conv(c, if up { 4 } else { Z * 2 }, 3),
    ));
    if !up {
        ops.push(("quant_conv".into(), Conv(2 * Z, 2 * Z, 1)))
    }
    ops
}

pub(super) fn layout(require: &mut impl FnMut(&str, &[usize], bool) -> Result<()>) -> Result<()> {
    use Op::*;
    for (p, op) in program(false).into_iter().chain(program(true)) {
        let mut conv = |key: &str, a, b, k| {
            require(&format!("{key}.weight"), &[b, a, k, k], true)?;
            require(&format!("{key}.bias"), &[b], false)
        };
        match op {
            Save | AddSkip => {}
            Conv(a, b, k) => conv(&p, a, b, k)?,
            Residual(a, b) => {
                conv(&format!("{p}.conv1"), a, b, 3)?;
                conv(&format!("{p}.conv2"), b, b, 3)?;
                if a != b {
                    conv(&format!("{p}.conv_shortcut"), a, b, 1)?;
                }
                require(&format!("{p}.norm1.gamma"), &[a, 1, 1, 1], false)?;
                require(&format!("{p}.norm2.gamma"), &[b, 1, 1, 1], false)?;
            }
            Attention(c) => {
                conv(&format!("{p}.to_qkv"), c, 3 * c, 1)?;
                conv(&format!("{p}.proj"), c, c, 1)?;
                require(&format!("{p}.norm.gamma"), &[c, 1, 1], false)?;
            }
            Up(c, _) | Down(c, _) => conv(&p, c, c, 3)?,
            Finish(c) => require(&format!("{p}.gamma"), &[c, 1, 1, 1], false)?,
        }
    }
    Ok(())
}

// A still occupies the last slot of a causal temporal pair. The preceding
// slot is zero on encoding and discarded on decoding, even on frame zero.
// TODO(proof #1217): each retained output subpixel reads a channel of its own input pixel.
fn up_channel(a: usize, sub: usize, inputs: usize, outputs: usize, temporal: bool) -> usize {
    let slots = if temporal { 8 } else { 4 };
    (slots * a + slots - 4 + sub) / (slots * outputs / inputs)
}

// TODO(proof #1217): each temporal pair preserves one input channel and supplies a zero history slot.
fn down_channel(a: usize, temporal: bool) -> Option<usize> {
    if temporal {
        (a % 2 == 1).then_some(a / 2)
    } else {
        Some(a)
    }
}

struct Map {
    w: usize,
    h: usize,
    x: Vec<f32>,
}

impl Map {
    fn norm(&mut self, dev: &Device, key: &str, act: bool) -> Result<()> {
        let scale = dev.model.weights.vector(&format!("{key}.gamma"))?;
        dit::rms(&mut self.x, &scale, 1e-12, 0.)?;
        if act {
            par_rows(&mut self.x, 4096, |_, r| {
                r.iter_mut().for_each(|x| *x = dit::silu(*x))
            })?
        }
        Ok(())
    }

    // TODO(proof #1217): each patch reads only valid source pixels, otherwise supplying zero padding.
    fn patches<T: Default + Copy + Send>(
        &self,
        k: usize,
        step: usize,
        start: usize,
        count: usize,
        pitch: usize,
        convert: impl Fn(f32) -> T + Sync,
    ) -> Result<Vec<T>> {
        let w = self.w / step;
        let c = self.x.len() / (self.w * self.h);
        let pad = if step == 1 { k / 2 } else { 0 };
        let mut patch = vec![T::default(); count * pitch];
        par_rows(&mut patch, pitch, |i, row| {
            let (r, s) = ((start + i) / w * step, (start + i) % w * step);
            for y in 0..k {
                for a in 0..k {
                    let (iy, ix) = ((r + y).wrapping_sub(pad), (s + a).wrapping_sub(pad));
                    if iy < self.h && ix < self.w {
                        let at = (iy * self.w + ix) * c;
                        for (j, &v) in self.x[at..][..c].iter().enumerate() {
                            row[(j * k + y) * k + a] = convert(v)
                        }
                    }
                }
            }
        })?;
        Ok(patch)
    }

    fn packed(&self, k: usize, step: usize, start: usize, count: usize, pitch: usize) -> Result<Vec<u8>> {
        Ok(self.patches(k, step, start, count, pitch, |v| {
            crate::fp8::f32_to_bf16_rne(v).to_le_bytes()
        })?
        .into_flattened())
    }

    fn conv(&self, dev: &mut Device, p: &str, k: usize, step: usize) -> Result<Self> {
        let (w, h) = (self.w / step, self.h / step);
        let bias = dev.model.weights.vector(&format!("{p}.bias"))?;
        let n = bias.len();
        let mut x = Vec::with_capacity(w * h * n);
        for start in (0..w * h).step_by(direct::TILE) {
            let count = direct::TILE.min(w * h - start);
            let width = self.x.len() / (self.w * self.h) * k * k;
            // VAE matrices are always BF16 (weights.rs never marks them FP8),
            // so pack patches straight to BF16 bytes on parallel rows. The
            // staged F32 patch path remains only for a hypothetical FP8 VAE
            // matrix. Card screen #679: packing took VAE decode at 512x512
            // from 33.1 s to 10.5 s with identical latent and PNG bytes.
            let packed = dev
                .model
                .weights
                .matrices
                .get(&format!("{p}.weight"))
                .is_some_and(|m| !m.fp8);
            let mut out = if packed {
                let out = dev.convolution(p, count, width, |first, rows, pitch| {
                    self.packed(k, step, start + first, rows, pitch)
                })?;
                dev.counts.patch_rows += count;
                out
            } else {
                let t = std::time::Instant::now();
                let patch = self.patches(k, step, start, count, width, |v| v)?;
                dev.counts.vae_pack_us += t.elapsed().as_micros();
                dev.linear(p, &patch)?
            };
            for row in out.chunks_mut(n) {
                for (v, b) in row.iter_mut().zip(&bias) {
                    *v += b
                }
            }
            x.extend(out)
        }
        Ok(Self { w, h, x })
    }

    fn run(mut self, dev: &mut Device, up: bool) -> Result<Vec<f32>> {
        use Op::*;
        let mut skip = None;
        for (p, op) in program(up) {
            dev.check()?;
            dev.owner.live.set_notes(format!("RGBA {p}"));
            match op {
                Save => skip = Some(self.x.clone()),
                Conv(_, _, k) => self = self.conv(dev, &p, k, 1)?,
                Finish(_) => self.norm(dev, &p, true)?,
                Residual(a, b) => {
                    let shortcut = if a == b {
                        self.x.clone()
                    } else {
                        self.conv(dev, &format!("{p}.conv_shortcut"), 1, 1)?.x
                    };
                    self.norm(dev, &format!("{p}.norm1"), true)?;
                    self = self.conv(dev, &format!("{p}.conv1"), 3, 1)?;
                    self.norm(dev, &format!("{p}.norm2"), true)?;
                    self = self.conv(dev, &format!("{p}.conv2"), 3, 1)?;
                    for (x, y) in self.x.iter_mut().zip(shortcut) {
                        *x += y
                    }
                }
                Attention(c) => {
                    let shortcut = self.x.clone();
                    self.norm(dev, &format!("{p}.norm"), false)?;
                    let qkv = self.conv(dev, &format!("{p}.to_qkv"), 1, 1)?;
                    let split = |i: usize| {
                        qkv.x
                            .chunks_exact(3 * c)
                            .flat_map(|r| r[i * c..][..c].iter().copied())
                            .collect::<Vec<_>>()
                    };
                    let mut q = split(0);
                    q.iter_mut().for_each(|v| *v /= (c as f32).sqrt());
                    tiled_attention(
                        &q,
                        &split(1),
                        &split(2),
                        &mut self.x,
                        self.w * self.h,
                        1,
                        c,
                        threads(),
                        dev.cancelled,
                    )?;
                    self = self.conv(dev, &format!("{p}.proj"), 1, 1)?;
                    for (x, y) in self.x.iter_mut().zip(shortcut) {
                        *x += y
                    }
                }
                AddSkip => {
                    let saved = skip.take().ok_or("missing final encoder shortcut")?;
                    if self.x.len() != saved.len() {
                        return Err("invalid final encoder shortcut".into());
                    }
                    for (v, prior) in self.x.iter_mut().zip(saved) {
                        *v += prior;
                    }
                }
                Up(c, temporal) => {
                    let shortcut = skip.take().ok_or("missing upsample shortcut")?;
                    let inputs = shortcut.len() / (self.w * self.h);
                    let (w, h) = (self.w * 2, self.h * 2);
                    let mut x = vec![0.; w * h * c];
                    par_rows(&mut x, c, |i, row| {
                        let j = (i / w / 2 * self.w + i % w / 2) * c;
                        row.copy_from_slice(&self.x[j..][..c]);
                    })?;
                    self = Map { w, h, x }.conv(dev, &p, 3, 1)?;
                    par_rows(&mut self.x, c, |i, row| {
                        let j = (i / w / 2 * (w / 2) + i % w / 2) * inputs;
                        let sub = (i / w % 2) * 2 + i % 2;
                        for (a, v) in row.iter_mut().enumerate() {
                            *v += shortcut[j + up_channel(a, sub, inputs, c, temporal)]
                        }
                    })?;
                }
                Down(c, temporal) => {
                    let shortcut = skip.take().ok_or("missing downsample shortcut")?;
                    let inputs = shortcut.len() / (self.w * self.h);
                    let width = self.w;
                    self = self.conv(dev, &p, 3, 2)?;
                    if c != inputs * if temporal { 2 } else { 1 } {
                        return Err("invalid encoder shortcut channels".into());
                    }
                    par_rows(&mut self.x, c, |i, row| {
                        let j = (i / (width / 2) * 2 * width + i % (width / 2) * 2) * inputs;
                        for (a, v) in row.iter_mut().enumerate() {
                            if let Some(channel) = down_channel(a, temporal) {
                                for sub in [0, 1, width, width + 1] {
                                    *v += shortcut[j + sub * inputs + channel] * 0.25;
                                }
                            }
                        }
                    })?;
                }
            }
        }
        Ok(self.x)
    }
}

pub(super) fn encode(dev: &mut Device, r: &Reference) -> Result<Vec<f32>> {
    let moments = Map {
        w: r.w,
        h: r.h,
        x: r.rgba.clone(),
    }
    .run(dev, false)?;
    let c = &dev.model.config;
    Ok(moments
        .chunks_exact(2 * Z)
        .flat_map(|row| (0..Z).map(move |j| (row[j] - c.mean[j]) / c.std[j]))
        .collect())
}

pub(super) fn decode(dev: &mut Device, r: &Request, mut x: Vec<f32>) -> Result<Vec<u8>> {
    // Isolate the decode stage split from flow-step tiles timed earlier.
    dev.counts.vae_pack_us = 0;
    dev.counts.vae_upload_us = 0;
    dev.counts.vae_prepare_us = 0;
    dev.counts.vae_run_us = 0;
    dev.counts.vae_download_us = 0;
    dev.counts.vae_png_us = 0;
    let c = &dev.model.config;
    for row in x.chunks_exact_mut(Z) {
        for j in 0..Z {
            row[j] = row[j] * c.std[j] + c.mean[j]
        }
    }
    let pixels = Map {
        w: r.width / SCALE,
        h: r.height / SCALE,
        x,
    }
    .run(dev, true)?;
    let t = std::time::Instant::now();
    let out = png(r.width, r.height, r.rgba, &pixels);
    dev.counts.vae_png_us = t.elapsed().as_micros();
    out
}

fn png(w: usize, h: usize, alpha: bool, pixels: &[f32]) -> Result<Vec<u8>> {
    if pixels.len() != w * h * 4 || pixels.iter().any(|x| !x.is_finite()) {
        return Err("invalid VAE image".into());
    }
    let channels = if alpha { 4 } else { 3 };
    let mut raw = Vec::with_capacity(h * (1 + w * channels));
    for row in pixels.chunks_exact(w * 4) {
        raw.push(0);
        for pixel in row.chunks_exact(4) {
            raw.extend(
                pixel[..channels]
                    .iter()
                    .map(|v| ((v + 1.) * 127.5).round() as u8),
            );
        }
    }
    Ok(decode::png_of(
        w as u32,
        h as u32,
        8,
        if alpha { 6 } else { 2 },
        0,
        &raw,
    ))
}

#[test]
fn png_roundtrip() {
    let map = Map {
        w: 2,
        h: 2,
        x: vec![1., 2., 3., 4.],
    };
    assert_eq!(
        map.patches(3, 1, 0, 1, 9, |v| v).unwrap(),
        [0., 0., 0., 0., 1., 2., 0., 3., 4.]
    );
    assert_eq!(
        map.patches(3, 2, 0, 1, 9, |v| v).unwrap(),
        [1., 2., 0., 3., 4., 0., 0., 0., 0.]
    );
    for alpha in [true, false] {
        let bytes = png(1, 1, alpha, &[1., 0., -1., -1.]).unwrap();
        let (im, a) = decode::edit_image(&bytes, &decode::DecodeLimits { max_pixels: 1 }).unwrap();
        assert_eq!(im.data, [255, 128, 0]);
        assert_eq!(a, alpha.then_some(vec![0]));
    }
}

#[test]
fn packed_patches_match_staged_bf16_with_padding_and_tails() {
    for channels in [4usize, 64, 144, 1152] {
        let map = Map {
            w: 8,
            h: 6,
            x: (0..8 * 6 * channels)
                .map(|i| (i as f32 - 19.) / 23.)
                .collect(),
        };
        for (k, step) in [(1, 1), (3, 1), (3, 2)] {
            let width = channels * k * k;
            let pitch = width.next_multiple_of(128);
            let rows = 48 / (step * step);
            let reference = map.patches(k, step, 0, rows, width, |x| x).unwrap();
            let expected: Vec<_> = reference
                .chunks_exact(width)
                .flat_map(|r| {
                    r.iter()
                        .map(|&x| crate::fp8::f32_to_bf16_rne(x))
                        .chain(std::iter::repeat_n(0, pitch - width))
                        .flat_map(u16::to_le_bytes)
                })
                .collect();
            let mut got = map.packed(k, step, 0, rows - 1, pitch).unwrap();
            got.extend(map.packed(k, step, rows - 1, 1, pitch).unwrap());
            assert!(expected == got);
        }
    }
}

#[test]
fn still_frame_residuals_retain_the_current_time_slot() {
    use Op::*;
    let encoder = program(false);
    let decoder = program(true);
    assert_eq!(
        encoder
            .iter()
            .filter(|(_, op)| matches!(op, AddSkip))
            .count(),
        1
    );
    assert!(!decoder.iter().any(|(_, op)| matches!(op, AddSkip)));
    for (up, ops) in [(false, encoder), (true, decoder)] {
        let mut channels = if up { 1152 } else { 96 };
        let mut seen = 0;
        for (_, op) in ops {
            match op {
                Up(outputs, temporal) => {
                    assert_eq!(temporal, seen < 3);
                    for a in 0..outputs {
                        for sub in 0..4 {
                            let got = up_channel(a, sub, channels, outputs, temporal);
                            let expected = match seen {
                                0 | 1 => a,
                                2 => a * 2 + 1,
                                3 => a * 2 + sub / 2,
                                _ => unreachable!(),
                            };
                            assert_eq!(got, expected);
                            assert!(got < channels);
                        }
                    }
                    channels = outputs;
                    seen += 1;
                }
                Down(outputs, temporal) => {
                    assert_eq!(temporal, seen > 0);
                    let mapping: Vec<_> = (0..outputs)
                        .filter_map(|i| down_channel(i, temporal))
                        .collect();
                    assert_eq!(mapping, (0..channels).collect::<Vec<_>>());
                    if temporal {
                        assert_eq!(down_channel(0, true), None);
                        assert_eq!(down_channel(1, true), Some(0));
                    }
                    channels = outputs;
                    seen += 1;
                }
                _ => {}
            }
        }
        assert_eq!(seen, 4);
    }
}

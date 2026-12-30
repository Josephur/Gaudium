//! The weights of the Gemma 4 audio encoder in the form the card reads them.

use super::G4aDims;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::safetensors::SafetensorsStore;
use crate::decisions::{g4_lane, g4a_s1_row};

/// The key scale of the attention: ln(1 + e) / ln 2 (the reference's `k_scale`).
pub fn key_scale() -> f32 {
    ((1.0f64 + std::f64::consts::E).ln() / std::f64::consts::LN_2) as f32
}

/// Weight kinds of one encoder layer: `ab_<kind>` in the generic recipe, `A<l>_<kind>` on the
/// card. Norm weights are BF16 (`f1_post_w` / `f2_post_w` carry the residual weight), the
/// distance table `rel` and the query scale `qs` f32 in the kernel's lane order.
pub const LAYER_WEIGHTS: &[&str] = &[
    "f1_pre_w", "f1a_W", "f1b_W", "f1_post_w", "npre_w", "q_W", "k_W", "v_W", "rel", "qs", "post_W", "npost_w",
    "lpre_w", "ls_W", "dw_W", "cn_w", "le_W", "f2_pre_w", "f2a_W", "f2b_W", "f2_post_w", "nout_w",
];

fn bf16_of<'a>(store: &'a SafetensorsStore, name: &str, count: u64) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    let meta = store
        .get(name)
        .map_err(|e| format!("audio weight {name}: {e}"))?;
    if meta.dtype != "BF16" || meta.nbytes as u64 != count * 2 {
        return Err(format!(
            "audio weight {name}: {} of {} bytes, expected {count} BF16 values",
            meta.dtype, meta.nbytes
        ));
    }
    store
        .tensor_data(name)
        .map_err(|e| format!("audio weight {name}: {e}"))
}

fn bf16_vals(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}

fn f32_bytes(v: impl Iterator<Item = f32>) -> Vec<u8> {
    v.flat_map(|x| x.to_le_bytes()).collect()
}

fn u16_bytes(v: impl Iterator<Item = u16>) -> Vec<u8> {
    v.flat_map(|x| x.to_le_bytes()).collect()
}

/// Lane of channel `c` in a converted BF16 block of 128 channels (the kernels' f32 order).
fn lane(c: u64) -> usize {
    ((c / 128) * 128 + g4_lane(c)) as usize
}

/// BF16 rounding of an f32 value.
fn rb(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16_rne(x))
}

/// The distance embeddings of the attention (`Gemma4AudioRelPositionalEncoding`) for distances
/// `0 .. band`, as the reference makes them in a BF16 model: its timescales, a distance's angles
/// and their sines and cosines each rounded to BF16. `{band, hid}` row-major.
pub fn pos_emb(hid: u64, band: u64) -> Vec<u16> {
    let half = (hid / 2) as usize;
    let inc = rb((-(10000f64.ln()) / (half.saturating_sub(1).max(1)) as f64) as f32);
    let mut e = vec![0u16; band as usize * hid as usize];
    for d in 0..band as usize {
        for i in 0..half {
            let ts = rb(rb(rb(i as f32) * inc).exp());
            let ang = rb(rb(d as f32) * ts);
            e[d * hid as usize + i] = f32_to_bf16_rne(ang.sin());
            e[d * hid as usize + half + i] = f32_to_bf16_rne(ang.cos());
        }
    }
    e
}

/// The checkpoint module of a layer's projection kind, with its outputs and inputs.
fn proj(d: &G4aDims, p: &str) -> Option<(&'static str, u64, u64)> {
    let (h, ff) = (d.hid, 4 * d.hid);
    Some(match p {
        "f1a" => ("feed_forward1.ffw_layer_1", ff, h),
        "f1b" => ("feed_forward1.ffw_layer_2", h, ff),
        "f2a" => ("feed_forward2.ffw_layer_1", ff, h),
        "f2b" => ("feed_forward2.ffw_layer_2", h, ff),
        "q" => ("self_attn.q_proj", h, h),
        "k" => ("self_attn.k_proj", h, h),
        "v" => ("self_attn.v_proj", h, h),
        "post" => ("self_attn.post", h, h),
        "ls" => ("lconv1d.linear_start", 2 * h, h),
        "le" => ("lconv1d.linear_end", h, h),
        _ => return None,
    })
}

/// The checkpoint norm weight of a layer's norm kind, and whether it carries the residual weight.
fn norm_of(k: &str) -> Option<(&'static str, bool)> {
    Some(match k {
        "f1_pre_w" => ("feed_forward1.pre_layer_norm.weight", false),
        "f1_post_w" => ("feed_forward1.post_layer_norm.weight", true),
        "npre_w" => ("norm_pre_attn.weight", false),
        "npost_w" => ("norm_post_attn.weight", false),
        "lpre_w" => ("lconv1d.pre_layer_norm.weight", false),
        "cn_w" => ("lconv1d.conv_norm.weight", false),
        "f2_pre_w" => ("feed_forward2.pre_layer_norm.weight", false),
        "f2_post_w" => ("feed_forward2.post_layer_norm.weight", true),
        "nout_w" => ("norm_out.weight", false),
        _ => return None,
    })
}

fn bound_field(b: &str) -> Option<&'static str> {
    Some(match b {
        "imin" => "input_min",
        "imax" => "input_max",
        "omin" => "output_min",
        "omax" => "output_max",
        _ => return None,
    })
}

/// f32 lane-order vector of 128 of a BF16 norm weight of `c <= 128` channels (zero past `c`).
fn lane_vec(vals: &[u16]) -> Vec<f32> {
    let mut out = vec![0f32; 128];
    for (c, &v) in vals.iter().enumerate() {
        out[lane(c as u64)] = bf16_to_f32(v);
    }
    out
}

/// Device bytes of the encoder weight `name`.
pub fn pack_weight(store: &SafetensorsStore, d: &G4aDims, name: &str) -> Result<Vec<u8>, String> {
    let t = |n: &str| format!("model.audio_tower.{n}");
    let one = f32_to_bf16_rne(1.0);
    let h = d.hid;
    Ok(match name {
        "A_c0_W" => bf16_of(store, &t("subsample_conv_projection.layer0.conv.weight"), d.c0 * 9)?.into_owned(),
        "A_c0_g" => f32_bytes(lane_vec(&bf16_vals(&bf16_of(store, &t("subsample_conv_projection.layer0.norm.weight"), d.c0)?)).into_iter()),
        "A_c1_g" => f32_bytes(lane_vec(&bf16_vals(&bf16_of(store, &t("subsample_conv_projection.layer1.norm.weight"), d.c1)?)).into_iter()),
        "A_c1_W" => {
            // [out][in][3][3] -> [out][tap][in]: the gathered rows hold nine neighbours of c0
            // row-major indices through the verified `g4a_s1_row` (inside the tensor and one
            // element each: `g4a_s1_row_inside` / `g4a_s1_row_distinct`, applied per axis)
            let w = bf16_vals(&bf16_of(store, &t("subsample_conv_projection.layer1.conv.weight"), d.c1 * d.c0 * 9)?);
            let (c0, c1) = (d.c0, d.c1);
            let mut b = vec![0u16; (c1 * c0 * 9) as usize];
            for o in 0..c1 {
                for ci in 0..c0 {
                    for k in 0..9 {
                        let dst = g4a_s1_row(g4a_s1_row(o, k, 9), ci, c0);
                        let src = g4a_s1_row(g4a_s1_row(o, ci, c0), k, 9);
                        b[dst as usize] = w[src as usize];
                    }
                }
            }
            u16_bytes(b.into_iter())
        }
        "A_inproj_W" => bf16_of(store, &t("subsample_conv_projection.input_proj_linear.weight"), h * d.in_width())?.into_owned(),
        "A_oneo_w" => u16_bytes(std::iter::repeat_n(one, d.out as usize)),
        "A_out_W" => bf16_of(store, &t("output_proj.weight"), d.out * h)?.into_owned(),
        "A_out_b" => f32_bytes(bf16_vals(&bf16_of(store, &t("output_proj.bias"), d.out)?).into_iter().map(bf16_to_f32)),
        "A_proj_W" | "A_rawproj_W" => bf16_of(store, "model.embed_audio.embedding_projection.weight", d.dec_hid * d.out)?.into_owned(),
        "A_raw_one" => u16_bytes(std::iter::repeat_n(one, d.spt as usize)),
        _ => {
            // A<l>_<kind>: one layer's weight or clamp bound
            let rest = name
                .strip_prefix('A')
                .ok_or_else(|| format!("no audio weight named {name}"))?;
            let us = rest.find('_').ok_or_else(|| format!("no audio weight named {name}"))?;
            let l: u64 = rest[..us]
                .parse()
                .map_err(|_| format!("no audio weight named {name}"))?;
            let kind = &rest[us + 1..];
            let base = format!("layers.{l}.");
            if let Some((src, resid)) = norm_of(kind) {
                let w = bf16_vals(&bf16_of(store, &t(&format!("{base}{src}")), h)?);
                // the residual weight is a power of two: its product with a BF16 value is exact
                let s = if resid { d.resw } else { 1.0 };
                u16_bytes(w.into_iter().map(|v| f32_to_bf16_rne(bf16_to_f32(v) * s)))
            } else if kind == "dw_W" {
                // [channel][1][tap] -> one column per tap
                let w = bf16_vals(&bf16_of(store, &t(&format!("{base}lconv1d.depthwise_conv1d.weight")), h * d.kw)?);
                // a transpose through the verified row-major index (`g4a_s1_row`)
                let mut b = vec![0u16; (h * d.kw) as usize];
                for ch in 0..h {
                    for i in 0..d.kw {
                        b[g4a_s1_row(i, ch, h) as usize] = w[g4a_s1_row(ch, i, d.kw) as usize];
                    }
                }
                u16_bytes(b.into_iter())
            } else if kind == "qs" {
                // (head_dim^-0.5 / ln 2) bf16(softplus(s)), lane order
                let dh = h / d.nh;
                let p = bf16_vals(&bf16_of(store, &t(&format!("{base}self_attn.per_dim_scale")), dh)?);
                let qsc = (1.0 / (dh as f64).sqrt() / std::f64::consts::LN_2) as f32;
                let mut out = vec![0f32; 128];
                for (i, &v) in p.iter().enumerate() {
                    let x = bf16_to_f32(v);
                    let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
                    out[lane(i as u64)] = qsc * rb(sp);
                }
                f32_bytes(out.into_iter())
            } else if kind == "rel" {
                // R[d] = W_rel e_d, a BF16 linear (f32 sums, one rounding); column d, each head's
                // channels in lane order
                let wr = bf16_vals(&bf16_of(store, &t(&format!("{base}self_attn.relative_k_proj.weight")), h * h)?);
                let e = pos_emb(h, d.band);
                let hh = h as usize;
                let mut out = vec![0f32; d.band as usize * hh];
                for dist in 0..d.band as usize {
                    let ef: Vec<f32> = e[dist * hh..(dist + 1) * hh].iter().map(|&v| bf16_to_f32(v)).collect();
                    for o in 0..hh {
                        let row = &wr[o * hh..(o + 1) * hh];
                        let acc: f64 = row.iter().zip(&ef).map(|(&w, &x)| f64::from(bf16_to_f32(w)) * f64::from(x)).sum();
                        out[dist * hh + lane(o as u64)] = rb(acc as f32);
                    }
                }
                f32_bytes(out.into_iter())
            } else {
                let (p, sfx) = kind
                    .rsplit_once('_')
                    .ok_or_else(|| format!("no audio weight named {name}"))?;
                let (module, nout, nin) = proj(d, p).ok_or_else(|| format!("no audio weight named {name}"))?;
                if sfx == "W" {
                    bf16_of(store, &t(&format!("{base}{module}.linear.weight")), nout * nin)?.into_owned()
                } else {
                    let field = bound_field(sfx).ok_or_else(|| format!("no audio weight named {name}"))?;
                    let v = bf16_of(store, &t(&format!("{base}{module}.{field}")), 1)?;
                    u16_bytes(std::iter::repeat_n(u16::from_le_bytes([v[0], v[1]]), 128))
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_distance_embeddings_follow_the_sinusoid_layout() {
        let e = pos_emb(1024, 12);
        // distance 0: sin 0 = 0, cos 0 = 1 in every pair
        assert!(e[..512].iter().all(|&v| v == 0));
        assert!(e[512..1024].iter().all(|&v| v == f32_to_bf16_rne(1.0)));
        // distance 1, timescale 1: sin(1), cos(1)
        assert_eq!(e[1024], f32_to_bf16_rne(1f32.sin()));
        assert_eq!(e[1024 + 512], f32_to_bf16_rne(1f32.cos()));
    }
}

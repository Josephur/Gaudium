//! The weights of the image pipeline: their description, packing and place.
//!
//! The same descriptions drive checkpoint admission, packing, HBM and matrix views.
use super::*;
use crate::fp8::{bf16_to_f32, e4m3_to_f32, f32_to_bf16_rne, quantize_rows_bf16};
use crate::safetensors::SafetensorsStore as Store;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub(super) struct Matrix {
    pub n: usize,
    pub k: usize,
    pub fp8: bool,
}

impl Matrix {
    pub fn pitch(self) -> usize {
        self.k.next_multiple_of(128)
    }
    pub fn columns(self) -> usize {
        self.n.next_multiple_of(128)
    }
    pub fn bytes(self) -> u64 {
        (self.pitch() * self.columns() * if self.fp8 { 1 } else { 2 }) as u64
    }
}

pub(super) struct Weights {
    pub text: Store,
    dit: Store,
    vae: Store,
    pub matrices: BTreeMap<String, Matrix>,
    pub precision: WeightPrecision,
    pub native: bool,
}

// TODO(rusty-bends-overhaul): only FP8 execution accepts native codes and no requested precision is downgraded.
fn resolved(p: WeightPrecision, native: bool) -> Result<WeightPrecision> {
    use WeightPrecision::*;
    if p == Fp8All {
        return Err("the vision tower and VAE require BF16".into());
    }
    match p.dense_fp8(native) {
        Some(true) => Ok(Fp8),
        Some(false) if native => Err("BF16 requested for native FP8 image weights".into()),
        Some(false) => Ok(Bf16),
        None => Err("image precision must be bf16 or fp8".into()),
    }
}

fn store_at(dir: &Path, part: &str, stem: &str) -> Result<Store> {
    Store::open_component(&dir.join(part), stem).map_err(|e| format!("{part}: {e}"))
}

impl Weights {
    // TODO(rusty-bends-overhaul): all three component indices and shards still match admission before upload.
    pub(super) fn unchanged(&self) -> Result<()> {
        [&self.text, &self.dit, &self.vae]
            .into_iter()
            .try_for_each(|store| store.unchanged().map_err(err))
    }

    #[cfg(test)]
    pub(super) fn empty(precision: WeightPrecision) -> Self {
        Self {
            text: Store::empty(),
            dit: Store::empty(),
            vae: Store::empty(),
            matrices: BTreeMap::new(),
            precision,
            native: false,
        }
    }

    pub fn open(dir: &Path, c: &Config, p: WeightPrecision) -> Result<Self> {
        let text = store_at(dir, "text_encoder", "model")?;
        let dit = store_at(dir, "transformer", "diffusion_pytorch_model")?;
        let vae = store_at(dir, "vae", "diffusion_pytorch_model")?;
        let mut w = Self {
            text,
            dit,
            vae,
            matrices: BTreeMap::new(),
            precision: p,
            native: false,
        };
        let mut native = false;
        let mut require = |name: &str, shape: &[usize], dense: bool| -> Result<()> {
            let store = w.store(name);
            let t = store.get(name).map_err(err)?;
            let count = shape.iter().product::<usize>();
            let width = source_width(name, &t.dtype, dense);
            let code = width == Some(1);
            if !t.shape.iter().copied().eq(shape.iter().map(|&x| x as u64))
                || width.and_then(|w| count.checked_mul(w)) != Some(t.nbytes)
            {
                return Err(format!(
                    "invalid {name}: expected {shape:?}, got {:?} {}",
                    t.shape, t.dtype
                ));
            }
            if dense {
                native |= code;
                let m = Matrix {
                    n: shape[0],
                    k: count / shape[0],
                    fp8: false,
                };
                if code {
                    scale(store, name, m)?;
                }
                w.matrices.insert(name.into(), m);
            }
            Ok(())
        };
        require(
            "model.language_model.embed_tokens.weight",
            &[c.text.vocab as usize, D],
            false,
        )?;
        require("model.language_model.norm.weight", &[D], false)?;
        for i in 0..c.text.n_layers {
            let prefix = format!("model.language_model.layers.{i}");
            let kv = c.text.kv_dim() as usize;
            for (key, n, k) in [
                ("self_attn.q_proj", D, D),
                ("self_attn.k_proj", kv, D),
                ("self_attn.v_proj", kv, D),
                ("self_attn.o_proj", D, D),
                ("mlp.up_proj", FF, D),
                ("mlp.gate_proj", FF, D),
                ("mlp.down_proj", D, FF),
            ] {
                require(&format!("{prefix}.{key}.weight"), &[n, k], true)?;
            }
            for (key, n) in [
                ("self_attn.q_norm", DH),
                ("self_attn.k_norm", DH),
                ("input_layernorm", D),
                ("post_attention_layernorm", D),
            ] {
                require(&format!("{prefix}.{key}.weight"), &[n], false)?;
            }
        }
        for i in 0..c.layers {
            for (name, n, k) in [
                ("attn.to_q", D, D),
                ("attn.to_k", D, D),
                ("attn.to_v", D, D),
                ("attn.to_out.0", D, D),
                ("img_mlp.gate_layer", FF, D),
                ("img_mlp.proj", FF, D),
                ("img_mlp.out", D, FF),
            ] {
                require(
                    &format!("transformer_blocks.{i}.{name}.weight"),
                    &[n, k],
                    true,
                )?;
            }
            for a in ["q", "k"] {
                require(
                    &format!("transformer_blocks.{i}.attn.norm_{a}.weight"),
                    &[DH],
                    false,
                )?;
            }
        }
        for (name, n, k) in [
            ("img_in", D, Z),
            ("proj_out", Z, D),
            ("txt_in.in_layer", D, D),
            ("txt_in.out_layer", D, D),
            ("modulation.1", 4 * D, D),
            ("norm_out.linear", D, D),
            ("time_text_embed.timestep_embedder.linear_1", D, 256),
            ("time_text_embed.timestep_embedder.linear_2", D, D),
        ] {
            require(&format!("{name}.weight"), &[n, k], true)?;
        }
        require("txt_in.text_norm.weight", &[D], false)?;
        vae::layout(&mut require)?;
        vision_layout(&c.vision, &mut require)?;
        for store in [&w.text, &w.dit] {
            for key in store.names().into_iter().filter(|k| k.contains("scale")) {
                let known = [".weight_scale_inv", ".weight_scale", ".scale_weight"]
                    .iter()
                    .find_map(|suffix| key.strip_suffix(suffix))
                    .map(|prefix| format!("{prefix}.weight"))
                    .is_some_and(|name| {
                        w.matrices.contains_key(&name)
                            && store
                                .find(&name)
                                .is_some_and(|m| m.dtype.starts_with("F8_"))
                    });
                if !known {
                    return Err(format!("unsupported image quantization metadata {key}"));
                }
            }
        }
        w.precision = resolved(p, native)?;
        w.native = native;
        for (key, m) in &mut w.matrices {
            m.fp8 = w.precision == WeightPrecision::Fp8 && !is_vae(key);
            if !super::super::direct_dense::fits(m.pitch() as u32, m.columns() as u32) {
                return Err(format!("unsupported projection {key}"));
            }
        }
        Ok(w)
    }

    fn store(&self, key: &str) -> &Store {
        if key.starts_with("model.") {
            &self.text
        } else if is_vae(key) {
            &self.vae
        } else {
            &self.dit
        }
    }
    pub fn bytes(&self, key: &str) -> Result<&[u8]> {
        self.store(key)
            .tensor_bytes(key)
            .map_err(err)?
            .ok_or_else(|| format!("unmapped {key}"))
    }
    pub fn vector(&self, key: &str) -> Result<Vec<f32>> {
        let dtype = &self.store(key).get(key).map_err(err)?.dtype;
        Ok(float_values(self.bytes(key)?, dtype))
    }

    // TODO(rusty-bends-overhaul): padded rows and columns are zero, row scales track only real outputs.
    pub fn pack(&self, key: &str, m: Matrix) -> Result<(Vec<u8>, Vec<f32>)> {
        self.store(key).stream_tensor_bytes(key, |raw| {
            if m.fp8 {
                if raw.len() == m.n * m.k {
                    let s = scale(self.store(key), key, m)?;
                    return pack_native(raw, m, &s);
                }
                let (codes, scales, _) =
                    quantize_rows_bf16(&bf16(raw).collect::<Vec<_>>(), m.n, m.k, threads())?;
                return Ok((pad(&codes, m, 1), scales));
            }
            if is_vae(key) && self.vae.get(key).map_err(err)?.dtype == "F32" {
                return Ok((pack_vae_f32(raw, m)?, vec![]));
            }
            Ok((pad(raw, m, 2), vec![]))
        })
    }
}

// TODO(rusty-bends-overhaul): F32 is a VAE source format only, and native FP8 is restricted to dense non-VAE weights.
fn source_width(name: &str, dtype: &str, dense: bool) -> Option<usize> {
    match dtype {
        "BF16" => Some(2),
        "F32" if is_vae(name) => Some(4),
        "F8_E4M3" | "F8_E4M3FN" if dense && !is_vae(name) => Some(1),
        _ => None,
    }
}

fn float_values(raw: &[u8], dtype: &str) -> Vec<f32> {
    if dtype == "F32" {
        raw.chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect()
    } else {
        bf16(raw).map(bf16_to_f32).collect()
    }
}

// TODO(rusty-bends-overhaul): round each real VAE weight once and keep all padded BF16 rows and columns zero.
fn pack_vae_f32(raw: &[u8], m: Matrix) -> Result<Vec<u8>> {
    if m.fp8 || raw.len() != m.n * m.k * 4 {
        return Err("invalid F32 VAE matrix".into());
    }
    let mut out = vec![0; m.bytes() as usize];
    for (row, dst) in raw
        .chunks_exact(m.k * 4)
        .zip(out.chunks_exact_mut(m.pitch() * 2))
    {
        for (src, target) in row.chunks_exact(4).zip(dst.chunks_exact_mut(2)) {
            let code = f32_to_bf16_rne(f32::from_le_bytes(src.try_into().unwrap()));
            if !bf16_to_f32(code).is_finite() {
                return Err("non-finite VAE weight".into());
            }
            target.copy_from_slice(&code.to_le_bytes());
        }
    }
    Ok(out)
}

pub(super) fn bf16(b: &[u8]) -> impl Iterator<Item = u16> + '_ {
    b.chunks_exact(2).map(|v| u16::from_le_bytes([v[0], v[1]]))
}

fn pad(raw: &[u8], m: Matrix, el: usize) -> Vec<u8> {
    let mut out = vec![0; m.bytes() as usize];
    for (src, dst) in raw
        .chunks_exact(m.k * el)
        .zip(out.chunks_mut(m.pitch() * el))
    {
        dst[..src.len()].copy_from_slice(src)
    }
    out
}

fn is_vae(key: &str) -> bool {
    ["encoder.", "decoder.", "post_quant_conv.", "quant_conv."]
        .iter()
        .any(|s| key.starts_with(s))
}

enum Scale {
    Row(Vec<f32>),
    Block(Vec<f32>),
}

fn scale(store: &Store, key: &str, m: Matrix) -> Result<Scale> {
    let base = key.strip_suffix(".weight").ok_or("expected weight")?;
    let names = [
        format!("{base}.weight_scale_inv"),
        format!("{base}.weight_scale"),
        format!("{base}.scale_weight"),
    ];
    let mut found = names.iter().filter_map(|n| store.find(n).map(|t| (n, t)));
    let Some((name, t)) = found.next() else {
        return Ok(Scale::Row(vec![1.; m.n]));
    };
    let grid = [m.n.div_ceil(128) as u64, m.k.div_ceil(128) as u64];
    let len = match t.shape.as_slice() {
        [] | [1] | [1, 1] => 1,
        [n] | [n, 1] if *n == m.n as u64 => m.n,
        dims if dims == grid => grid.iter().product::<u64>() as usize,
        _ => return Err(format!("invalid {name} scale shape")),
    };
    if found.next().is_some()
        || t.nbytes
            != len
                * match t.dtype.as_str() {
                    "F32" => 4,
                    "BF16" => 2,
                    _ => 0,
                }
    {
        return Err(format!("invalid {name} scale metadata"));
    }
    let raw = store.tensor_data(name).map_err(err)?;
    let mut s = float_values(&raw, &t.dtype);
    if s.len() != len || s.iter().any(|x| !x.is_normal() || *x <= 0.) {
        return Err(format!("invalid {name} scale"));
    }
    if len == 1 {
        s.resize(m.n, s[0])
    }
    Ok(if len > 1 && t.shape == grid {
        Scale::Block(s)
    } else {
        Scale::Row(s)
    })
}

// E4M3FN has one extra finite exponent. Halving its whole row exactly represents
// large codes on the device, with compensation in the output scale.
fn pack_native(raw: &[u8], m: Matrix, scale: &Scale) -> Result<(Vec<u8>, Vec<f32>)> {
    let mut out = vec![0; m.bytes() as usize];
    let mut scales = vec![1.; m.n];
    for (i, row) in raw.chunks_exact(m.k).enumerate() {
        let values = |j: usize| {
            e4m3_to_f32(row[j])
                * match scale {
                    Scale::Row(s) => s[i],
                    Scale::Block(s) => s[(i / 128) * m.k.div_ceil(128) + j / 128],
                }
        };
        let mut max = 0f32;
        for j in 0..m.k {
            let x = values(j);
            if !x.is_finite() {
                return Err("nonfinite native FP8 weight".into());
            }
            max = max.max(x.abs())
        }
        let s = match scale {
            Scale::Row(s) if max <= 240. * s[i] => s[i],
            Scale::Row(s) => 2. * s[i],
            Scale::Block(_) => {
                crate::fp8::weight_scale_quotient(max).map_or(1., crate::fp8::pow2_ceil)
            }
        };
        if !s.is_normal() {
            return Err("unrepresentable native scale".into());
        }
        scales[i] = s;
        for j in 0..m.k {
            out[i * m.pitch() + j] = crate::fp8::f32_to_e4m3(values(j) / s)
        }
    }
    Ok((out, scales))
}

fn vision_layout(
    v: &crate::vision::VisionSpec,
    require: &mut impl FnMut(&str, &[usize], bool) -> Result<()>,
) -> Result<()> {
    let (h, ff, m) = (
        v.hidden as usize,
        v.intermediate as usize,
        v.merged_width() as usize,
    );
    require(
        "model.visual.pos_embed.weight",
        &[v.n_pos as usize, h],
        false,
    )?;
    require(
        "model.visual.patch_embed.proj.weight",
        &[h, 3, 2, 16, 16],
        false,
    )?;
    require("model.visual.patch_embed.proj.bias", &[h], false)?;
    let mut pair = |k: &str, n, kdim| {
        if kdim > 0 {
            require(&format!("model.visual.{k}.weight"), &[n, kdim], false)?
        } else {
            require(&format!("model.visual.{k}.weight"), &[n], false)?
        }
        require(&format!("model.visual.{k}.bias"), &[n], false)
    };
    for i in 0..v.depth {
        for (name, n, k) in [
            ("attn.qkv", 3 * h, h),
            ("attn.proj", h, h),
            ("mlp.linear_fc1", ff, h),
            ("mlp.linear_fc2", h, ff),
            ("norm1", h, 0),
            ("norm2", h, 0),
        ] {
            pair(&format!("blocks.{i}.{name}"), n, k)?;
        }
    }
    for i in 0..=v.deepstack.len() {
        let name = if i == 0 {
            "merger".to_string()
        } else {
            format!("deepstack_merger_list.{}", i - 1)
        };
        pair(&format!("{name}.norm"), if i == 0 { h } else { m }, 0)?;
        pair(&format!("{name}.linear_fc1"), m, m)?;
        pair(&format!("{name}.linear_fc2"), D, m)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn original_vae_f32_converts_only_convolutions() {
        let key = "decoder.conv_in.weight";
        assert_eq!(source_width(key, "BF16", true), Some(2));
        assert_eq!(source_width(key, "F32", true), Some(4));
        assert_eq!(source_width(key, "F8_E4M3", true), None);
        assert_eq!(source_width("img_in.weight", "F32", true), None);
        assert_eq!(source_width("norm.weight", "F8_E4M3FN", false), None);
        let dir = crate::engine::test_dir::TestDir::new("image_f32_vae");
        let header = br#"{"decoder.conv_in.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"decoder.conv_in.bias":{"dtype":"F32","shape":[2],"data_offsets":[16,24]}}"#;
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend(header);
        let values = [1.0001f32, -1.75, 0.33, -0.1, 1.0001, -0.0001234];
        raw.extend(values.into_iter().flat_map(f32::to_le_bytes));
        std::fs::write(dir.join("diffusion_pytorch_model.safetensors"), raw).unwrap();
        let m = Matrix {
            n: 2,
            k: 2,
            fp8: false,
        };
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
            let mut w = Weights::empty(precision);
            w.vae = Store::open_component(&dir, "diffusion_pytorch_model").unwrap();
            assert_eq!(w.vector("decoder.conv_in.bias").unwrap(), values[4..]);
            let (packed, scale) = w.pack(key, m).unwrap();
            let expected: Vec<_> = values[..4]
                .iter()
                .flat_map(|&v| f32_to_bf16_rne(v).to_le_bytes())
                .collect();
            assert_eq!(packed, pad(&expected, m, 2));
            assert!(scale.is_empty());
        }
        assert!(pack_vae_f32(&[0; 15], m).is_err());
        assert!(pack_vae_f32(&[255; 16], m).is_err());
    }

    #[test]
    fn image_component_reload() {
        let dir = crate::engine::test_dir::TestDir::new("image_component");
        let header = br#"{"a.weight":{"dtype":"F8_E4M3","shape":[2,2],"data_offsets":[0,4]},"a.weight_scale_inv":{"dtype":"F32","shape":[2],"data_offsets":[4,12]},"b.weight":{"dtype":"BF16","shape":[2,2],"data_offsets":[12,20]}}"#;
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend(header);
        raw.extend([56, 184, 56, 0]);
        raw.extend(0.5f32.to_le_bytes());
        raw.extend(2f32.to_le_bytes());
        raw.extend([0, 63, 0, 191, 0, 64, 0, 0]);
        let stem = "diffusion_pytorch_model";
        std::fs::write(dir.join("part.safetensors"), &raw).unwrap();
        std::fs::write(dir.join(format!("{stem}.safetensors.index.json")),r#"{"weight_map":{"a.weight":"part.safetensors","b.weight":"part.safetensors","a.weight_scale_inv":"part.safetensors"}}"#).unwrap();
        let open = || Store::open_component(&dir, stem).unwrap();
        assert!(Store::open_component(&dir, "../model").is_err());
        assert!(Store::open_component(&dir, "").is_err());
        let m = Matrix {
            n: 2,
            k: 2,
            fp8: true,
        };
        {
            let w = Weights {
                text: open(),
                dit: open(),
                vae: open(),
                precision: WeightPrecision::Fp8,
                native: true,
                matrices: BTreeMap::new(),
            };
            w.unchanged().unwrap();
            for key in ["a.weight", "b.weight"] {
                let (codes, scales) = w.pack(key, m).unwrap();
                assert_eq!(codes.len() as u64, m.bytes());
                assert_eq!(e4m3_to_f32(codes[0]) * scales[0], 0.5);
                assert_eq!(e4m3_to_f32(codes[128]) * scales[1], 2.);
            }
        }
        raw[8 + header.len() + 4..][..4].fill(0);
        std::fs::write(dir.join("part.safetensors"), raw).unwrap();
        assert!(scale(&open(), "a.weight", m).is_err());
        let mut weights = Weights::empty(WeightPrecision::Bf16);
        weights.vae = open();
        std::fs::remove_file(dir.join(format!("{stem}.safetensors.index.json"))).unwrap();
        assert!(weights.unchanged().is_err());
        std::fs::rename(
            dir.join("part.safetensors"),
            dir.join("consolidated.safetensors"),
        )
        .unwrap();
        assert!(Store::open(&*dir).is_ok());
        assert!(Store::open_component(&dir, stem).is_err());
        std::fs::copy(
            dir.join("consolidated.safetensors"),
            dir.join(format!("{stem}.safetensors")),
        )
        .unwrap();
        assert_eq!(open().len(), 3);
    }

    #[test]
    fn precision_and_padding() {
        use WeightPrecision::*;
        assert_eq!(resolved(Auto, true).unwrap(), Fp8);
        assert_eq!(resolved(Auto, false).unwrap(), Bf16);
        assert!(resolved(Fp8All, false).is_err());
        assert_eq!(resolved(Fp8, false).unwrap(), Fp8);
        assert!(resolved(Bf16, true).is_err() && resolved(Lbf16, false).is_err());
        let m = Matrix {
            n: 2,
            k: 2,
            fp8: true,
        };
        assert_eq!(m.bytes(), 128 * 128);
        assert_eq!(Matrix { fp8: false, ..m }.bytes(), 2 * m.bytes());
        let (v, s) = pack_native(&[0x7e, 0x38, 0xb8, 0], m, &Scale::Row(vec![0.5, 2.])).unwrap();
        assert_eq!(e4m3_to_f32(v[0]) * s[0], 224.);
        assert_eq!(e4m3_to_f32(v[128]) * s[1], -2.);
        assert!(v[2..128].iter().all(|x| *x == 0));
        assert!(pack_native(&[127; 4], m, &Scale::Row(vec![1.; 2])).is_err());
    }
}

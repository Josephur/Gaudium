//! Gemma 4 weight packer and RoPE table generator.
//!
//! Produces the exact HBM byte image of every device tensor the Gemma 4 graphs
//! (`engine::gemma4`) declare, straight from the zero-copy mmap'd Safetensors shards:
//!
//! - `W_qg` / `W_k` / `W_v`: projection rows stored in **lane order** inside each 128-row block
//!   (`core::gemma4::lane_in_block`), so every GEMM output arrives in the order the attention
//!   front-end kernel loads it and no shuffle runs on the card.
//! - `qn_w` / `kn_w`: per-head norm weights as f32 tables in the kernels' deinterleaved view.
//! - RoPE cos/sin tables `{128 * rv, Lmax}` per attention kind (sliding: every pair rotated;
//!   global: "proportional", the leading pairs only, the rest `cos 1 / sin 0`).
//! - Every other matrix is borrowed unchanged from the checkpoint (`Cow::Borrowed`).

#[path = "gemma4_live.rs"]
pub(crate) mod live;

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::core::gemma4::{deinterleave_channel_table, lane_in_block, natural_channel};
use crate::engine::gemma4::G4Dims;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::model_spec::ModelSpec;
use crate::safetensors::{SafetensorsStore, TensorMeta};

/// Weight packer for the Gemma 4 family (E2B / E4B / 12B / 31B text decoders, BF16 checkpoints).
pub struct Gemma4Packer<'a> {
    store: &'a SafetensorsStore,
    spec: &'a ModelSpec,
    dims: &'a G4Dims,
    patched: Option<&'a Images>,
}

fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn bf16_scalar(v: f32) -> Vec<u8> {
    f32_to_bf16_rne(v).to_le_bytes().to_vec()
}

/// Destination row of projection row `r` (lane order inside each 128-row block).
pub fn lane_order_row(r: u64) -> u64 {
    (r / 128) * 128 + lane_in_block(r % 128)
}

/// Builds the `(cos, sin)` f32 tables `{128 * rv, lmax}` of one attention kind in the kernels'
/// view: element `128 b + 64 h + j` of a row holds channel pair `128 b + nat(h, j)`, which turns
/// by `pos * theta^(-2 i / head_dim)`; pairs at or beyond `pairs` are not rotated.
pub fn build_g4_rope_tables(
    head_dim: u64,
    pairs: u64,
    theta: f64,
    lmax: usize,
) -> (Vec<u8>, Vec<u8>) {
    let rv = pairs.div_ceil(128) as usize;
    let width = 128 * rv;
    // Per-lane frequency (`None`: an unrotated lane inside a rotated vector).
    let mut lane_freq: Vec<Option<f64>> = vec![None; width];
    for b in 0..rv {
        for h in 0..2u64 {
            for j in 0..64u64 {
                let i = 128 * (b as u64) + natural_channel(h, j);
                if i < pairs {
                    lane_freq[128 * b + (64 * h + j) as usize] =
                        Some(theta.powf(-2.0 * (i as f64) / (head_dim as f64)));
                }
            }
        }
    }
    let mut c = vec![1.0f32; width * lmax];
    let mut s = vec![0.0f32; width * lmax];
    for pos in 0..lmax {
        let p = pos as f64;
        let base = pos * width;
        for (lane, f) in lane_freq.iter().enumerate() {
            if let Some(freq) = f {
                let a = p * freq;
                c[base + lane] = a.cos() as f32;
                s[base + lane] = a.sin() as f32;
            }
        }
    }
    (f32_slice_to_bytes(&c), f32_slice_to_bytes(&s))
}

impl<'a> Gemma4Packer<'a> {
    pub fn new(store: &'a SafetensorsStore, spec: &'a ModelSpec, dims: &'a G4Dims) -> Self {
        Self {
            store,
            spec,
            dims,
            patched: None,
        }
    }

    /// The checkpoint the weights come from.
    pub(crate) fn store(&self) -> &'a SafetensorsStore {
        self.store
    }

    fn tensor_ref(&self, suffix: &str) -> Result<(String, &'a TensorMeta), String> {
        let full = format!("{}{}", self.spec.text_prefix, suffix);
        let meta = self
            .store
            .get(&full)
            .map_err(|e| format!("missing safetensors weight '{full}': {e}"))?;
        Ok((full, meta))
    }

    fn raw_bytes(&self, name: &str) -> Result<&'a [u8], String> {
        self.store
            .tensor_bytes(name)
            .map_err(|e| format!("read '{name}': {e}"))?
            .ok_or_else(|| format!("weight '{name}' is lazy/unmapped (expected mapped tensor)"))
    }

    pub(crate) fn with_images(mut self, patched: &'a Images) -> Self {
        self.patched = Some(patched);
        self
    }

    pub(crate) fn edited(&self, name: &str) -> bool {
        self.patched.is_some_and(|p| p.contains_key(name))
    }

    /// The bytes of a weight in BF16 and in the checkpoint's order. `strict`: the file's own ones, for
    /// a weight that is changed before it is used.
    // TODO(rusty-bends-overhaul): bytes made from FP8 codes are never handed to a patch.
    fn raw(&self, source: &Source, strict: bool) -> Result<Cow<'a, [u8]>, String> {
        let (full, t) = self.tensor_ref(&source.suffix)?;
        if let (false, "F8_E4M3", &[rows, cols]) = (strict, t.dtype.as_str(), &source.shape[..]) {
            return crate::engine::fp8_pack::matrix_bf16(self.store, &full, [rows, cols]);
        }
        let count = source.shape.iter().try_fold(2u64, |n, x| n.checked_mul(*x));
        if t.dtype != "BF16"
            || count != Some(t.nbytes as u64)
            || (strict && t.byte_offset % 2 != 0)
            || ((strict || source.shape.len() == 2)
                && t.shape != source.shape
                && !(source.shape == [1] && t.shape.is_empty()))
        {
            return Err(format!(
                "weight '{full}' needs aligned BF16 {:?}, got {} {:?} ({} bytes)",
                source.shape, t.dtype, t.shape, t.nbytes
            ));
        }
        let raw = self.raw_bytes(&full)?;
        if raw.len() != t.nbytes {
            return Err(format!("weight '{full}' has truncated data"));
        }
        Ok(Cow::Borrowed(raw))
    }

    /// Refuses an FP8 checkpoint with a matrix this packer cannot read. Reads no weight.
    // TODO(rusty-bends-overhaul): every matrix of a layer that a load packs is one of these.
    pub(crate) fn check_matrices(&self) -> Result<(), String> {
        const MATRICES: [&str; 9] = ["W_qg", "W_k", "W_v", "W_o", "W_gate", "W_up", "W_down", "W_pg", "W_pp"];
        let layers = (0..self.dims.n_layers).flat_map(|l| MATRICES.map(|m| format!("L{l}_{m}")));
        // (a layer without one of them has no source for it)
        let sources = layers.chain(["W_plm".into()]).filter_map(|name| self.source(&name).ok());
        let all = sources.filter_map(|s| Some((format!("{}{}", self.spec.text_prefix, s.suffix), <[u64; 2]>::try_from(s.shape).ok()?)));
        crate::engine::fp8_pack::check_matrices(self.store, all)
    }

    // TODO(rusty-bends-overhaul): each expanded selector resolves to exactly one planned
    // checkpoint weight. Validate the entire staged set before uploading any of it.
    pub(crate) fn prepare(
        &self,
        patch: &crate::weight_patch::Patch,
        plan: &BTreeMap<String, u64>,
    ) -> Result<Images, String> {
        let mut todo = patch.resolve(&self.spec.text_prefix, self.dims.n_layers)?;
        let mut images = Images::new();
        let mut total = 0u64;
        for (device, &expected) in plan {
            // Skip generated constants, drafter tensors, FP8 scales and rotary tables.
            let Ok(source) = self.source(device) else {
                continue;
            };
            let Some(edits) = todo.remove(&source.suffix) else {
                continue;
            };
            let raw = self.raw(&source, true)?;
            total = total
                .checked_add(raw.len() as u64)
                .filter(|n| *n <= 4 << 30)
                .ok_or("selected tensors exceed 4 GiB of host staging")?;
            let mut bytes = raw.to_vec();
            for edit in edits {
                edit.apply(&mut bytes, &source.shape, 1.)
                    .map_err(|e| format!("{}: {e}", source.suffix))?;
            }
            let packed = source.pack(Cow::Owned(bytes))?;
            let size = if self.dims.fp8 && crate::engine::fp8_graph::is_fp8_matrix(device) {
                packed.len() / 2
            } else {
                packed.len()
            };
            if size as u64 != expected {
                return Err(format!(
                    "'{device}' patched size {size} does not match {expected}"
                ));
            }
            images.insert(device.clone(), packed.into_owned());
        }
        if let Some(name) = todo.keys().next() {
            return Err(format!("'{name}' is not a planned Gemma 4 text weight"));
        }
        Ok(images)
    }

    /// RoPE tables of the global (`full_attention`) layers: `rope_c` / `rope_s`.
    pub fn global_rope_tables(&self, lmax: usize) -> (Vec<u8>, Vec<u8>) {
        let d = self.dims;
        build_g4_rope_tables(d.g_dh, d.g_pairs, d.g_theta, lmax)
    }

    /// RoPE tables of the sliding layers: `rope_sc` / `rope_ss`.
    pub fn sliding_rope_tables(&self, lmax: usize) -> (Vec<u8>, Vec<u8>) {
        let d = self.dims;
        build_g4_rope_tables(d.s_dh, d.s_pairs, d.s_theta, lmax)
    }

    /// Packs a named device weight tensor into its exact HBM byte representation.
    pub fn pack_weight(&self, name: &str) -> Result<Cow<'a, [u8]>, String> {
        if let Some(bytes) = self.patched.and_then(|m| m.get(name)) {
            return Ok(Cow::Borrowed(bytes));
        }
        let d = self.dims;
        let scalar = match name {
            "embed_scale" => Some((d.hid as f32).sqrt()),
            "plm_scale" if d.ple > 0 => Some(ple_scales(d)[0]),
            "ple_scale" if d.ple > 0 => Some(ple_scales(d)[1]),
            "ple_mix" if d.ple > 0 => Some(ple_scales(d)[2]),
            _ => None,
        };
        if let Some(x) = scalar {
            return Ok(Cow::Owned(bf16_scalar(x)));
        }
        let source = self.source(name)?;
        source.pack(self.raw(&source, false)?)
    }

    /// Asks the kernel to read the checkpoint bytes of `name` now, for a later [`pack_weight`]
    /// (nothing to do for a weight the checkpoint does not map).
    ///
    /// [`pack_weight`]: Self::pack_weight
    pub fn read_ahead(&self, name: &str) {
        let mapped = |s: Source| self.raw_bytes(&format!("{}{}", self.spec.text_prefix, s.suffix));
        if let Ok(raw) = self.source(name).and_then(mapped) {
            crate::safetensors::advise_willneed(raw);
        }
    }

    fn source(&self, name: &str) -> Result<Source, String> {
        let d = self.dims;
        let hid = d.hid;
        let pw = d.n_layers as u64 * d.ple;
        let matrix = |suffix: &str, shape: &[u64]| {
            Ok(Source {
                suffix: suffix.to_owned(),
                shape: shape.to_vec(),
                layout: Layout::Plain,
            })
        };
        let vector = |suffix: &str, n: u64| matrix(suffix, &[n]);
        let lanes = |suffix: &str, n: u64| {
            Ok(Source {
                suffix: suffix.to_owned(),
                shape: vec![n, hid],
                layout: Layout::Lanes,
            })
        };
        let norm = |suffix: &str, n: u64| {
            Ok(Source {
                suffix: suffix.to_owned(),
                shape: vec![n],
                layout: Layout::Norm,
            })
        };
        match name {
            "embed_table" => return matrix("embed_tokens.weight", &[d.vocab, hid]),
            "w_final" => return vector("norm.weight", hid),
            "ple_table" if d.ple > 0 => {
                return matrix("embed_tokens_per_layer.weight", &[d.vocab, pw])
            }
            "W_plm" if d.ple > 0 => return matrix("per_layer_model_projection.weight", &[pw, hid]),
            "w_plm" if d.ple > 0 => return vector("per_layer_projection_norm.weight", d.ple),
            _ => (),
        }
        let rest = name
            .strip_prefix('L')
            .ok_or_else(|| format!("unknown Gemma 4 weight tensor '{name}'"))?;
        let sep = rest
            .find('_')
            .ok_or_else(|| format!("malformed layer weight tensor '{name}'"))?;
        let l: usize = rest[..sep]
            .parse()
            .map_err(|_| format!("invalid layer index in '{name}'"))?;
        if l >= d.n_layers {
            return Err(format!("layer index out of range in '{name}'"));
        }
        let what = &rest[sep + 1..];
        let lp = format!("layers.{l}.");
        let ap = format!("{lp}self_attn.");
        let glob = d.is_global(l);
        let shared = d.is_shared(l);
        let (nkv, dh) = d.heads(glob);
        let nh = d.nh;
        let inter = d.layer_inter(l);

        match what {
            "w_in" => vector(&format!("{lp}input_layernorm.weight"), hid),
            "w_pa" => vector(&format!("{lp}post_attention_layernorm.weight"), hid),
            "w_post" => vector(&format!("{lp}pre_feedforward_layernorm.weight"), hid),
            "w_pf" => vector(&format!("{lp}post_feedforward_layernorm.weight"), hid),
            "ls" => vector(&format!("{lp}layer_scalar"), 1),
            "W_gate" => matrix(&format!("{lp}mlp.gate_proj.weight"), &[inter, hid]),
            "W_up" => matrix(&format!("{lp}mlp.up_proj.weight"), &[inter, hid]),
            "W_down" => matrix(&format!("{lp}mlp.down_proj.weight"), &[hid, inter]),
            "W_o" => matrix(&format!("{ap}o_proj.weight"), &[hid, nh * dh]),
            "W_qg" => lanes(&format!("{ap}q_proj.weight"), nh * dh),
            "qn_w" => norm(&format!("{ap}q_norm.weight"), dh),
            "W_k" if !shared => lanes(&format!("{ap}k_proj.weight"), nkv * dh),
            "W_v" if !shared && !(glob && d.keqv) => lanes(&format!("{ap}v_proj.weight"), nkv * dh),
            "kn_w" if !shared => norm(&format!("{ap}k_norm.weight"), dh),
            "W_pg" if d.ple > 0 => {
                matrix(&format!("{lp}per_layer_input_gate.weight"), &[d.ple, hid])
            }
            "W_pp" if d.ple > 0 => {
                matrix(&format!("{lp}per_layer_projection.weight"), &[hid, d.ple])
            }
            "w_pl" if d.ple > 0 => vector(&format!("{lp}post_per_layer_input_norm.weight"), hid),
            _ => Err(format!("unsupported Gemma 4 weight tensor '{name}'")),
        }
    }
}

/// The factors of the per-layer inputs: of the pass input's projection, of the token's own row,
/// and of their sum.
pub(crate) fn ple_scales(d: &G4Dims) -> [f32; 3] {
    [(d.hid as f64).powf(-0.5) as f32, (d.ple as f32).sqrt(), 2.0f64.powf(-0.5) as f32]
}

// TODO(rusty-bends-overhaul): every patch destination is aligned and contained in the
// reserved weight arena. The arena suballocator gives each name an exclusive interval.
pub(crate) fn validate_destination(
    arena: &crate::synapse::device::HbmArena,
    addr: u64,
    bytes: u64,
) -> Result<(), String> {
    let end = addr
        .checked_sub(arena.base())
        .and_then(|n| n.checked_add(bytes));
    if addr == 0
        || addr % crate::verified::g4v_arena_step() != 0
        || bytes == 0
        || addr.checked_add(bytes).is_none()
        || end.is_none_or(|e| e > arena.used())
    {
        return Err("invalid weight patch destination".into());
    }
    Ok(())
}

pub(crate) type Images = BTreeMap<String, Vec<u8>>;

#[derive(Clone, Copy)]
enum Layout {
    Plain,
    Lanes,
    Norm,
}

struct Source {
    suffix: String,
    shape: Vec<u64>,
    layout: Layout,
}

impl Source {
    fn pack<'a>(&self, src: Cow<'a, [u8]>) -> Result<Cow<'a, [u8]>, String> {
        match self.layout {
            Layout::Plain => Ok(src),
            Layout::Lanes => {
                let rows = self.shape[0];
                if rows % 128 != 0 {
                    return Err("incomplete projection row block".into());
                }
                let row_bytes = self.shape[1] as usize * 2;
                let mut dst = vec![0u8; src.len()];
                for r in 0..rows {
                    let from = r as usize * row_bytes;
                    let to = lane_order_row(r) as usize * row_bytes;
                    dst[to..to + row_bytes].copy_from_slice(&src[from..from + row_bytes]);
                }
                Ok(Cow::Owned(dst))
            }
            Layout::Norm => {
                let w: Vec<_> = src
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&x| bf16_to_f32(u16::from_le_bytes(x)))
                    .collect();
                Ok(Cow::Owned(f32_slice_to_bytes(&deinterleave_channel_table(
                    &w,
                ))))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_patch_precedes_lane_order_and_fp8_and_never_updates_the_cache() {
        use crate::engine::gemma4::{tests::e2b, G4NormMode};
        use crate::engine::gemma4_fp8::G4Fp8Packer;
        use crate::weight_patch::Patch;
        use std::fs;
        let spec = e2b();
        let mut dims = G4Dims::from_spec(&spec, 64, G4NormMode::Row).unwrap();
        let rows = dims.nh * dims.s_dh;
        let n = rows * dims.hid * 2;
        let dir = std::env::temp_dir().join(format!("g4-patch-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let tensor = "layers.0.self_attn.q_proj.weight";
        let header = format!(
            r#"{{"{}{tensor}":{{"dtype":"BF16","shape":[{rows},{}],"data_offsets":[0,{n}]}}}}"#,
            spec.text_prefix, dims.hid
        );
        let mut file = (header.len() as u64)
            .next_multiple_of(8)
            .to_le_bytes()
            .to_vec();
        file.extend(header.as_bytes());
        file.resize(file.len().next_multiple_of(8), b' ');
        file.resize(file.len() + n as usize, 0);
        fs::write(dir.join("model.safetensors"), file).unwrap();
        let store = SafetensorsStore::open(&dir).unwrap();
        let patch=Patch::parse(&format!(r#"{{"format":"gaudium-patch-1","name":"row","weights":[{{"tensor":"{tensor}","rows":[1,2],"cols":[0,1],"op":"replace","value":1}}]}}"#)).unwrap();
        let name = "L0_W_qg";
        let plan = |bytes| BTreeMap::from([(name.to_owned(), bytes)]);
        let packer = Gemma4Packer::new(&store, &spec, &dims);
        assert!(packer.prepare(&patch, &BTreeMap::new()).is_err());
        assert!(packer.prepare(&patch, &plan(n - 1)).is_err());
        let prepared = packer.prepare(&patch, &plan(n)).unwrap();
        let offset = 64 * dims.hid as usize;
        assert_eq!(
            &prepared[name][offset * 2..offset * 2 + 2],
            &0x3f80u16.to_le_bytes()
        );
        assert!(packer.pack_weight(name).unwrap().iter().all(|&b| b == 0));
        dims.fp8 = true;
        let base = Gemma4Packer::new(&store, &spec, &dims);
        let changed = base.prepare(&patch, &plan(n / 2)).unwrap();
        let edited = Gemma4Packer::new(&store, &spec, &dims).with_images(&changed);
        let pack = |p| G4Fp8Packer::new(p, &dims, BTreeMap::new(), Some(dir.clone()));
        let codes = |p: &G4Fp8Packer| p.pack(name).unwrap().into_owned();
        let original = codes(&pack(&base));
        let fp8 = pack(&edited);
        let now = codes(&fp8);
        assert_ne!(now[offset], original[offset]);
        assert_eq!(fp8.stats().from_cache, 0);
        assert_eq!(fp8.pack("L0_W_qg_scale").unwrap().len(), rows as usize * 4);
        let again = pack(&base);
        assert_eq!(original, codes(&again));
        assert_eq!(again.stats().from_cache, 1);
        fs::remove_dir_all(dir).unwrap();
    }

    /// A published FP8 file gives the matrices of a BF16 file of the same values, in the order of the
    /// lanes, and is no source of a patch, whose edits are of the file's own numbers.
    #[test]
    fn an_fp8_checkpoint_packs_as_its_values() {
        use crate::engine::gemma4::{tests::e2b, G4NormMode};
        let spec = e2b();
        let dims = G4Dims::from_spec(&spec, 64, G4NormMode::Row).unwrap();
        let [rows, cols] = [dims.nh * dims.s_dh, dims.hid];
        let n = rows * cols;
        let base = std::env::temp_dir().join(format!("g4-fp8-file-{}", std::process::id()));
        let tensor = format!("{}layers.0.self_attn.q_proj.weight", spec.text_prefix);
        let write = |kind: &str, header: String, data: Vec<u8>| {
            let dir = base.join(kind);
            std::fs::create_dir_all(&dir).unwrap();
            let file = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &data].concat();
            std::fs::write(dir.join("model.safetensors"), file).unwrap();
            SafetensorsStore::open(&dir).unwrap()
        };
        // (codes of 1.0 to 1.875 and a scale of 0.5 a row, so that BF16 holds every value)
        let code = |i: u64| 0x38 | (i / 3 % 8) as u8;
        let codes = (0..n).map(code).chain((0..rows).flat_map(|_| 0x3F00u16.to_le_bytes())).collect();
        let fp8 = write("fp8", format!(
            r#"{{"{tensor}":{{"dtype":"F8_E4M3","shape":[{rows},{cols}],"data_offsets":[0,{n}]}},"{tensor}_scale":{{"dtype":"BF16","shape":[{rows},1],"data_offsets":[{n},{}]}}}}"#,
            n + 2 * rows
        ), codes);
        let values = (0..n).flat_map(|i| crate::fp8::f32_to_bf16_rne(crate::fp8::e4m3_to_f32(code(i)) * 0.5).to_le_bytes()).collect();
        let bf16 = write("bf16", format!(r#"{{"{tensor}":{{"dtype":"BF16","shape":[{rows},{cols}],"data_offsets":[0,{}]}}}}"#, 2 * n), values);
        let packer = |store| Gemma4Packer::new(store, &spec, &dims);
        assert_eq!(packer(&fp8).pack_weight("L0_W_qg").unwrap(), packer(&bf16).pack_weight("L0_W_qg").unwrap());
        packer(&fp8).read_ahead("L0_W_qg");
        let source = packer(&fp8).source("L0_W_qg").unwrap();
        assert!(packer(&fp8).raw(&source, true).unwrap_err().contains("F8_E4M3"));
        // the other matrices of the layer are missing
        assert!(packer(&fp8).check_matrices().unwrap_err().contains("missing"));
        std::fs::remove_dir_all(base).unwrap();
    }

    #[test]
    fn weight_patch_destinations_are_bounded_and_aligned() {
        let mut a = crate::synapse::device::HbmArena::new(4096, 2048);
        a.suballoc(512, 256).unwrap();
        assert!(validate_destination(&a, 4352, 256).is_ok());
        for (address, n) in [
            (4096, 0),
            (4098, 2),
            (3840, 256),
            (4352, 257),
            (4096, u64::MAX),
        ] {
            assert!(validate_destination(&a, address, n).is_err());
        }
    }

    fn rd(b: &[u8], i: usize) -> f32 {
        f32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])
    }

    #[test]
    fn lane_order_rows_are_a_permutation_of_each_block() {
        let mut seen = vec![false; 512];
        for r in 0..512u64 {
            let d = lane_order_row(r);
            assert_eq!(d / 128, r / 128, "a row stays inside its 128-row block");
            assert!(!seen[d as usize]);
            seen[d as usize] = true;
        }
        // even channels fill the first half of a block, odd channels the second
        assert_eq!(lane_order_row(0), 0);
        assert_eq!(lane_order_row(2), 1);
        assert_eq!(lane_order_row(1), 64);
        assert_eq!(lane_order_row(129), 128 + 64);
    }

    #[test]
    fn sliding_rope_rotates_every_pair_and_global_only_the_leading_quarter() {
        // sliding: head 256, 128 pairs, theta 1e4
        let (c, s) = build_g4_rope_tables(256, 128, 1.0e4, 3);
        assert_eq!(c.len(), 128 * 3 * 4);
        for lane in 0..128 {
            assert_eq!(rd(&c, lane), 1.0);
            assert_eq!(rd(&s, lane), 0.0);
        }
        // position 1, lane (h = 0, j = 0) is channel pair 0: angle 1 rad
        assert!((rd(&c, 128) - 1.0f32.cos()).abs() < 1e-6);
        assert!((rd(&s, 128) - 1.0f32.sin()).abs() < 1e-6);
        // lane (h = 1, j = 0) is channel pair nat(1, 0) = 2: frequency 1e4^(-4 / 256)
        let f2 = 1.0e4f64.powf(-4.0 / 256.0);
        assert!((rd(&c, 128 + 64) - (f2.cos() as f32)).abs() < 1e-6);

        // global: head 512, int(0.25 * 512 / 2) = 64 rotated pairs, theta 1e6; divisor is the head dim
        let (gc, gs) = build_g4_rope_tables(512, 64, 1.0e6, 2);
        assert_eq!(gc.len(), 128 * 2 * 4);
        let mut rotated = 0;
        for lane in 0..128usize {
            let h = (lane / 64) as u64;
            let j = (lane % 64) as u64;
            let i = natural_channel(h, j);
            let (cv, sv) = (rd(&gc, 128 + lane), rd(&gs, 128 + lane));
            if i < 64 {
                let f = 1.0e6f64.powf(-2.0 * (i as f64) / 512.0);
                assert!((cv - (f.cos() as f32)).abs() < 1e-6);
                assert!((sv - (f.sin() as f32)).abs() < 1e-6);
                rotated += 1;
            } else {
                assert_eq!(cv, 1.0);
                assert_eq!(sv, 0.0);
            }
        }
        assert_eq!(rotated, 64);
    }
}

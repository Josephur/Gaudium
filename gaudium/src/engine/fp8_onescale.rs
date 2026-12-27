//! FP8-143 dense weights with one power-of-two scale per matrix, and the scale table that cancels
//! those scales on the card without a dequantising pass.
//!
//! Shared by engines whose GEMMs run at exponent biases 7/7, so that every product leaves the
//! power-of-two factor `2^(ka + kb)` on its BF16 output. Usable by a model whose layer
//!
//! - normalises the query and key heads and both sub-layer outputs (post norms) scale-invariantly:
//!   the Q, K, `o_proj` and `down_proj` factors vanish there;
//! - uses V and the MLP up projection linearly: their factors move into the next cast scale;
//! - applies its attention and MLP gates through a non-linearity: the kernel rescales them first.
//!
//! A layer without post norms (residual added straight from `o_proj` / `down_proj`) needs the
//! per-row dequantising form of [`super::fp8_pack`] instead.
//!
//! Activation scales come from the model's table (`L<l>_{h, core, h2, m}`,
//! [`super::fp8_graph::ActCalibrator`]); [`layer_table`] writes the factors into the `[64] f32`
//! table (slots [`sidx`]) that the FP8 producer kernels read.
use super::fp8_pack::{amax_bf16, encode_bf16};
use crate::fp8::{cache_map_fp8, cache_scales, cache_store_fp8, e4m3_to_f32, weight_scale_quotient, FP8_MAX};
use crate::checkpoint_id::{describe, hash_checkpoint};
use crate::engine::{fp8_pack, EngineConfig};
use crate::fp8::ActScale;
use crate::model_spec::ModelSpec;
use crate::safetensors::MappedShard;
use crate::synapse::recipe_cache::Sha256;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};

/// What an FP8 weight upload needs beyond the checkpoint.
pub(crate) struct Fp8Files {
    /// The model's activation-scale table (`L<l>_{h, core, h2, m}`).
    pub(crate) act: BTreeMap<String, ActScale>,
    /// Optional directory of quantised matrices: this checkpoint's own ([`cache_of`]) below `--fp8-cache`.
    pub(crate) cache: Option<PathBuf>,
    /// Which checkpoint that is, for a person ([`Self::label`]).
    pub(crate) about: String,
}

/// The file in a checkpoint's folder that says which one it is. No load reads it.
const ABOUT: &str = "checkpoint.txt";

impl Fp8Files {
    /// The files of a load of `spec`, none when it runs BF16 weights. `calibrate` is the command
    /// that writes a missing table.
    pub(crate) fn of(cfg: &EngineConfig, spec: &ModelSpec, calibrate: &str) -> Result<Option<Self>, String> {
        match Self::of_kept(cfg, spec, calibrate)? {
            Some((_, kept)) if !kept.is_empty() => Err(format!(
                "{} keeps the matrices of {kept:?} in BF16, which this engine cannot do",
                fp8_pack::act_path_of(cfg).display()
            )),
            files => Ok(files.map(|f| f.0)),
        }
    }

    /// [`Self::of`] for an engine that can keep matrices in BF16: with the sites the table keeps
    /// (`ModelSpec::bf16_sites`).
    pub(crate) fn of_kept(cfg: &EngineConfig, spec: &ModelSpec, calibrate: &str) -> Result<Option<(Self, BTreeSet<String>)>, String> {
        if !spec.fp8_weights {
            return Ok(None);
        }
        let path = fp8_pack::act_path_of(cfg);
        let (act, kept) = fp8_pack::load_act_table_kept(&path, spec).map_err(|e| format!("{e} ({calibrate})"))?;
        if cfg.verbose {
            eprintln!(
                "[gaudium] precision: FP8 dense projections (one power-of-two scale per matrix), {} activation sites from {}",
                act.len(),
                path.display()
            );
        }
        Ok(Some((Self { act, ..Self::matrix_cache(cfg) }, kept)))
    }

    /// Matrix conversions without a calibrated trunk, e.g. a separately selected readout.
    pub(crate) fn matrix_cache(cfg: &EngineConfig) -> Self {
        let cache = fp8_pack::cache_dir_of(cfg).and_then(|dir| cache_of(&dir, &cfg.model_dir));
        let about = cache.as_ref().map_or(String::new(), |_| about(&cfg.model_dir));
        Self { act: Default::default(), cache, about }
    }

    /// Before a load stores its first matrix: makes the checkpoint's folder, and writes into a new one which
    /// checkpoint it is for, as its name does not tell. One that was there stays as it is.
    // TODO(rusty-bends-overhaul): the file is written only by the load that made the folder, and once.
    pub(crate) fn label(&self) {
        let Some(own) = &self.cache else { return };
        let _ = own.parent().map(std::fs::create_dir_all);
        if std::fs::create_dir(own).is_ok() {
            let done = std::fs::File::create_new(own.join(ABOUT)).and_then(|mut f| f.write_all(self.about.as_bytes()));
            if let Err(e) = done {
                eprintln!("[gaudium] FP8 cache {}: {ABOUT}, a note for people, was not written: {e}", own.display());
            }
        }
    }
}

/// What a person reads in the folder of the checkpoint in `model`.
fn about(model: &Path) -> String {
    let path = std::fs::canonicalize(model).unwrap_or_else(|_| model.into());
    let files = describe(model).unwrap_or_else(|e| format!("not known ({e})\n"));
    format!(
        "The engine converted the matrices in this folder to FP8 from the checkpoint at\n{}\nas its files were then (bytes, time of the last change, name):\n{files}\nThis file is for people; the engine never reads it. When the checkpoint's files change, their times\nincluded, the engine makes a new folder and leaves this one.\n",
        path.display()
    )
}

/// The folder below `dir` that holds the matrices of the checkpoint in `model` and of no other. Its name
/// comes from the files of the checkpoint and from this form of its codes, so weights that were replaced
/// are converted again. Nothing outside it is read or changed, also not the matrices that older programs
/// left in `dir` itself, which name no checkpoint. `None`, with a line in the log, when the checkpoint
/// cannot be told from another one: the load converts its weights and keeps nothing.
// TODO(rusty-bends-overhaul): two checkpoints with different digests never share an entry.
fn cache_of(dir: &Path, model: &Path) -> Option<PathBuf> {
    let mut h = Sha256::new();
    h.update_str("gaudium-fp8-onescale-1");
    if let Err(e) = hash_checkpoint(&mut h, model) {
        eprintln!("[gaudium] FP8 cache {}: not used, the checkpoint cannot be told from another one ({e})", dir.display());
        return None;
    }
    let own = match unlinked(&dir.join(format!("checkpoint-{}", &h.finalize_hex()[..16]))) {
        Ok(own) => own,
        Err(why) => {
            eprintln!("[gaudium] FP8 cache {}: not used, this load converts its weights and keeps nothing: {why}", dir.display());
            return None;
        }
    };
    if !own.exists() && dir.exists() {
        eprintln!("[gaudium] FP8 cache {}: nothing of this checkpoint yet, so this load converts its weights once and keeps them in {}", dir.display(), own.display());
    }
    Some(own)
}

/// The folder `own` of a checkpoint, which may be a link to a folder of the same name, moved to another
/// drive: then that one. An error for a link to anything else, for matrices that are links, as they could be
/// those of another checkpoint or files outside the cache, and for whatever cannot be looked at.
// TODO(rusty-bends-overhaul): there is no folder yet, or the real one has the checkpoint's name, and every
// name in it was seen and is no matrix behind a link.
fn unlinked(own: &Path) -> Result<PathBuf, String> {
    let at = |path: &Path, e: std::io::Error| format!("{}: {e}", path.display());
    let mut real = own.to_path_buf();
    match std::fs::symlink_metadata(own) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(real),
        Err(e) => return Err(at(own, e)),
        Ok(m) if m.is_symlink() => {
            real = std::fs::canonicalize(own).map_err(|e| format!("{} is a link that leads nowhere ({e})", own.display()))?;
            if real.file_name() != own.file_name() {
                return Err(format!("{} is a link to {}, which is not a folder of this checkpoint", own.display(), real.display()));
            }
        }
        Ok(_) => {}
    }
    for f in std::fs::read_dir(&real).map_err(|e| at(&real, e))? {
        let f = f.map_err(|e| at(&real, e))?;
        let name = f.file_name();
        let matrix = [".w8", ".scale"].iter().any(|end| name.as_encoded_bytes().ends_with(end.as_bytes()));
        if matrix && f.file_type().map_err(|e| at(&f.path(), e))?.is_symlink() {
            return Err(format!("{} is a link", f.path().display()));
        }
    }
    Ok(real)
}

/// Scale-table slots of one layer (`[64] f32`).
pub(crate) mod sidx {
    /// Cast scale of the attention input (`2^k`, attention-input norm output).
    pub(crate) const ATTN_IN: u32 = 0;
    /// Rescale of the attention gate projection before the sigmoid.
    pub(crate) const ATTN_GATE: u32 = 1;
    /// Cast scale of the gated attention output (`o_proj` input), over the V factor.
    pub(crate) const AO: u32 = 2;
    /// Cast scale of the MLP input (pre-feed-forward norm output).
    pub(crate) const MLP_IN: u32 = 3;
    /// Rescale of the MLP gate projection before silu.
    pub(crate) const MLP_GATE: u32 = 4;
    /// Cast scale of the SwiGLU output (`down_proj` input), over the up factor.
    pub(crate) const ACT: u32 = 5;
    /// Factor of the values stored as FP8 ([`super::store_values`]); 0 where they stay BF16.
    pub(crate) const V_STORE: u32 = 6;
}

/// Per-tensor power-of-two scale exponent: the largest `kb` with `amax * 2^kb <= 240`.
// TODO(rusty-bends-overhaul): kb is the largest integer with amax * 2^kb <= FP8_MAX (no saturation).
pub(crate) fn pow2_exponent(amax: f32) -> i32 {
    if weight_scale_quotient(amax).is_none() {
        return 0;
    }
    let mut k = (FP8_MAX / amax).log2().floor() as i32;
    while amax * 2f32.powi(k) > FP8_MAX {
        k -= 1;
    }
    while amax * 2f32.powi(k + 1) <= FP8_MAX {
        k += 1;
    }
    k
}

/// Quantises a BF16 matrix to FP8-143 with one power-of-two scale: returns the codes and `kb`
/// (`W8 = e4m3_rne(W * 2^kb)`). Runs on every host core.
pub(crate) fn quantize_pow2(src: &[u8]) -> Result<(Vec<u8>, i32), String> {
    if src.len() % 2 != 0 {
        return Err("BF16 tensor has an odd byte count".into());
    }
    let src = src.as_chunks::<2>().0;
    let threads = std::thread::available_parallelism().map_or(8, |t| t.get()).clamp(1, 32);
    let per = src.len().div_ceil(threads).max(1 << 16);
    let top = crate::threads::scope(|s| {
        let parts: Vec<_> = src.chunks(per).map(|part| s.spawn(move || amax_bf16(part))).collect();
        // (a NaN of one part has to survive the others)
        parts.into_iter().map(|h| crate::threads::wait(h).unwrap_or(f32::NAN)).fold(0f32, |m, v| if m.is_nan() || v <= m { m } else { v })
    })?;
    if !top.is_finite() {
        return Err("BF16 tensor holds a NaN or infinity".into());
    }
    let kb = pow2_exponent(top);
    let scale = 2f32.powi(kb);
    let mut out = vec![0u8; src.len()];
    crate::threads::scope(|s| {
        for (part, out) in src.chunks(per).zip(out.chunks_mut(per)) {
            s.spawn(move || encode_bf16(part, scale, out));
        }
    })?;
    Ok((out, kb))
}

/// The FP8 codes of one matrix: quantised by this load, or mapped from the FP8 cache.
pub(crate) enum Codes {
    Owned(Vec<u8>),
    Mapped(MappedShard),
}

impl Codes {
    pub(crate) fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Owned(v) => v,
            Self::Mapped(m) => m.as_bytes(),
        }
    }
}

/// [`quantize_pow2`] of an `[n, k]` BF16 matrix through the optional FP8 cache directory
/// (`--fp8-cache`): entry `<name>_onescale`, in the house format with the one scale repeated per
/// row, so it cannot be taken for a per-row entry of the same matrix. `src` is read only when the
/// directory does not hold the matrix. A directory that takes no file costs the conversion at every load.
// TODO(rusty-bends-overhaul): a cache entry is used only when all n scales are one power of two.
pub(crate) fn load_matrix<'a>(
    cache: Option<&Path>,
    name: &str,
    n: usize,
    k: usize,
    src: impl FnOnce() -> Result<Cow<'a, [u8]>, String>,
) -> Result<(Codes, i32), String> {
    let entry = format!("{name}_onescale");
    if let Some(dir) = cache {
        let hit = cache_map_fp8(dir, &entry, n, k)
            .map_err(|e| format!("read FP8 cache entry {entry}: {e}"))?;
        if let Some((codes, scale)) = hit {
            let kb = one_exponent(&scale)
                .ok_or_else(|| format!("FP8 cache entry {entry} does not hold one power-of-two scale"))?;
            return Ok((Codes::Mapped(codes), kb));
        }
    }
    let src = src()?;
    if src.len() != 2 * n * k {
        return Err(format!("{name}: {} bytes are not a BF16 [{n}, {k}] matrix", src.len()));
    }
    let (w8, kb) = quantize_pow2(&src).map_err(|e| {
        let row = src.chunks(2 * k).position(|r| !amax_bf16(r.as_chunks().0).is_finite());
        format!("{name}: {e}{}", row.map_or(String::new(), |r| format!(" (row {r} of {n})")))
    })?;
    if let Some(dir) = cache {
        if let Err(e) = cache_store_fp8(dir, &entry, &w8, &vec![2f32.powi(-kb); n]) {
            eprintln!("[gaudium] FP8 cache entry {entry} was not kept in {}: {e}", dir.display());
        }
    }
    Ok((Codes::Owned(w8), kb))
}

/// Whether [`load_matrix`] takes the matrix `name` `[n, k]` from `cache`.
// TODO(rusty-bends-overhaul): a matrix that counts as cached is one a load does not convert.
pub(crate) fn cached(cache: Option<&Path>, name: &str, n: u64, k: u64) -> bool {
    cache.is_some_and(|dir| matches!(cache_scales(dir, &format!("{name}_onescale"), n as usize, k as usize), Ok(Some(_))))
}

/// The matrices of `all`, `(name, n, k)`, that a load converts, for [`in_memory`]: those `cache` does not
/// hold. One from the cache is a mapped file. `coded`: the checkpoint holds them in FP8 of its own scales,
/// and each is BF16 while it is converted ([`fp8_pack::matrix_bf16`]).
// TODO(rusty-bends-overhaul): never below the codes that are alive at one moment.
pub(crate) fn conversion<'c, N, I>(cache: Option<&'c Path>, all: I, coded: bool) -> impl Iterator<Item = [u64; 2]> + use<'c, N, I>
where
    N: AsRef<str>,
    I: Iterator<Item = (N, u64, u64)>,
{
    all.filter(move |(name, n, k)| !cached(cache, name.as_ref(), *n, *k)).map(move |(_, n, k)| [n * k, if coded { 2 * n * k } else { 0 }])
}

/// `kb` when every dequantising scale is the same normal `2^-kb`.
fn one_exponent(scale: &[f32]) -> Option<i32> {
    let &s = scale.first()?;
    let bits = s.to_bits();
    (s.is_normal() && s > 0.0 && bits.trailing_zeros() >= 23 && scale.iter().all(|x| x.to_bits() == bits))
        .then(|| 127 - (bits >> 23) as i32)
}

/// Per-tensor scale exponents of one layer's FP8 projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LayerKb {
    pub(crate) q: i32,
    pub(crate) k: i32,
    pub(crate) v: i32,
    pub(crate) gate: i32,
    pub(crate) o: i32,
    pub(crate) mlp_gate: i32,
    pub(crate) mlp_up: i32,
    pub(crate) mlp_down: i32,
}

/// The layer's `[64] f32` scale table (`sidx` slots 0..6, rest zero), after checking that
/// every factor left on a BF16 product stays where the scale-invariant consumers tolerate it.
// TODO(rusty-bends-overhaul): every factor is a finite power of two; Q/K factors >= 2^-2 (RMS eps
// 1e-5 stays negligible), post-norm input factors in [2^-6, 2^60] (eps 1e-8, BF16 range).
pub(crate) fn layer_table(layer: usize, ka: [i32; 4], kb: LayerKb) -> Result<[f32; 64], String> {
    let [ka_in, k_ao, ka_mlp, k_act] = ka;
    let check = |what: &str, e: i32, lo: i32, hi: i32| -> Result<(), String> {
        if (lo..=hi).contains(&e) {
            Ok(())
        } else {
            Err(format!(
                "layer {layer}: FP8 {what} factor 2^{e} is outside [2^{lo}, 2^{hi}] (activation table or weights out of range)"
            ))
        }
    };
    check("query", ka_in + kb.q, -2, 60)?;
    check("key", ka_in + kb.k, -2, 60)?;
    check("value", ka_in + kb.v, -40, 60)?;
    check("o_proj output", k_ao + kb.o, -6, 60)?;
    check("down_proj output", k_act + kb.mlp_down, -6, 60)?;
    check("attention gate", ka_in + kb.gate, -60, 60)?;
    check("MLP gate", ka_mlp + kb.mlp_gate, -60, 60)?;
    check("MLP up", ka_mlp + kb.mlp_up, -60, 60)?;
    for (what, e) in [("attention input", ka_in), ("attention output", k_ao), ("MLP input", ka_mlp), ("MLP act", k_act)] {
        check(what, e, -60, 60)?;
    }
    let p = |e: i32| 2f32.powi(e);
    let mut t = [0f32; 64];
    t[sidx::ATTN_IN as usize] = p(ka_in);
    t[sidx::ATTN_GATE as usize] = p(-(ka_in + kb.gate));
    t[sidx::AO as usize] = p(k_ao - ka_in - kb.v);
    t[sidx::MLP_IN as usize] = p(ka_mlp);
    t[sidx::MLP_GATE as usize] = p(-(ka_mlp + kb.mlp_gate));
    t[sidx::ACT as usize] = p(k_act - ka_mlp - kb.mlp_up);
    Ok(t)
}

/// The largest `vs` for which no value `V = W8 x8` a layer can produce passes `FP8_MAX` as
/// `V * 2^vs`. `codes`: the `[n, gain.len()]` matrix, `gain`: the factor of the norm on each input
/// after its RMS is 1, `ka`: the exponent the input is cast with.
///
/// The bound comes from the weights alone: an input whose RMS is 1 has length `sqrt(k)`, so row `c`
/// gives at most `|| W8_c gain || sqrt(k) 2^ka`. It is reached by an input parallel to that row, so
/// real values stay some octaves below, where FP8 has the same relative precision.
// TODO(rusty-bends-overhaul): for every input of RMS <= 1, |V| * 2^vs <= FP8_MAX (no saturation).
pub(crate) fn value_exponent(codes: &[u8], gain: &[f32], ka: i32) -> Result<i32, String> {
    let k = gain.len();
    if k == 0 || codes.is_empty() || codes.len() % k != 0 {
        return Err(format!("{} value codes are not rows of {k}", codes.len()));
    }
    // An input cast to FP8 grows by at most 2^-4 of itself or half a subnormal step (2^-10); the rest
    // is room for the BF16 roundings of the norm, the product and the scaling (2^-8 each).
    let (grow, step) = (1.0625f64 * 1.02, 2f64.powi(-10));
    let value: Vec<f64> = (0..=255u8).map(|c| f64::from(e4m3_to_f32(c))).collect();
    let scale = f64::from(k as u32).sqrt() * 2f64.powi(ka) * grow;
    let mut top = 0f64;
    for row in codes.chunks_exact(k) {
        let (mut sq, mut abs) = (0f64, 0f64);
        for (&c, &g) in row.iter().zip(gain) {
            let w = value[usize::from(c)];
            sq += (w * f64::from(g)).powi(2);
            abs += w.abs();
        }
        let bound = sq.sqrt() * scale + abs * step;
        if !bound.is_finite() {
            return Err("a value weight or its norm is not finite".into());
        }
        top = top.max(bound);
    }
    Ok(pow2_exponent(top as f32))
}

/// [`value_exponent`] of the values of BF16 `weights`, `[n, k]`, whose input is the mean over streams of
/// a normed vector times the gains of its stream, `gains` with `k` factors each. It holds for the weights
/// and the input as they are and rounded to FP8: each is then at most a sixteenth larger.
// TODO(rusty-bends-overhaul): for every input of RMS <= 1 a stream, |V| * 2^vs <= FP8_MAX (no saturation).
pub(crate) fn bound_exponent(weights: &[f32], gains: &[&[f32]]) -> Result<i32, String> {
    let k = gains.first().map_or(0, |g| g.len());
    if k == 0 || weights.is_empty() || !weights.len().is_multiple_of(k) || gains.iter().any(|g| g.len() != k) {
        return Err(format!("{} value weights are not rows of {k}", weights.len()));
    }
    let grow = 1.0625f64 * 1.0625 * 1.02;
    let mut top = 0f64;
    for row in weights.chunks_exact(k) {
        let length = |g: &[f32]| row.iter().zip(g).map(|(w, g)| (f64::from(*w) * f64::from(*g)).powi(2)).sum::<f64>().sqrt();
        let mean = gains.iter().map(|g| length(g)).sum::<f64>() / gains.len() as f64;
        // (`max` drops a NaN)
        if !mean.is_finite() {
            return Err("a value weight or its norm is not finite".into());
        }
        top = top.max(mean);
    }
    let top = top * (k as f64).sqrt() * grow;
    if !top.is_finite() {
        return Err("a value weight or its norm is not finite".into());
    }
    Ok(pow2_exponent(top as f32))
}

/// Has the layer of `table` ([`layer_table`]) store its values as FP8 `V * 2^vs`. The attention
/// output is then twice the stored value (the FP8 softmax reports half the sum of its weights), so
/// the cast of the `o_proj` input takes both factors out.
// TODO(rusty-bends-overhaul): AO * 2 * V_STORE is the AO of the table with BF16 values.
pub(crate) fn store_values(layer: usize, table: &mut [f32; 64], vs: i32) -> Result<(), String> {
    let (s, ao) = (2f32.powi(vs), &mut table[sidx::AO as usize]);
    *ao /= 2.0 * s;
    // both go through BF16 registers as they are
    if !(s.is_normal() && ao.is_normal()) {
        return Err(format!("layer {layer}: FP8 value factor 2^{vs} is out of range"));
    }
    table[sidx::V_STORE as usize] = s;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_input_a_norm_can_give_saturates_the_stored_values() {
        // rows of very different size, a norm that amplifies a few channels: the input parallel to a
        // row is the worst one, and it has to survive the casts of the card.
        let (n, k) = (8usize, 512usize);
        let gain: Vec<f32> = (0..k).map(|i| if i % 97 == 0 { 6.0 } else { 0.3 + (i % 5) as f32 * 0.2 }).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 7919) as f32 * 0.013).sin() * 0.02 * (1 + i / k) as f32).collect();
        let (codes, _) = quantize_pow2(&bf16_bytes(&w)).unwrap();
        for ka in [-2, 0, 5] {
            let vs = value_exponent(&codes, &gain, ka).unwrap();
            let mut top = 0f32;
            for row in codes.chunks_exact(k) {
                let dir: Vec<f32> = row.iter().zip(&gain).map(|(&c, g)| e4m3_to_f32(c) * g).collect();
                let rms = (dir.iter().map(|x| x * x).sum::<f32>() / k as f32).sqrt();
                let x: Vec<f32> = dir.iter().zip(&gain).map(|(d, g)| d / rms * g).collect();
                let v: f32 = row.iter().zip(&x).map(|(&c, x)| e4m3_to_f32(c) * (x * 2f32.powi(ka)).clamp(-FP8_MAX, FP8_MAX)).sum();
                top = top.max(v.abs() * 2f32.powi(vs));
            }
            assert!(top <= FP8_MAX && top > FP8_MAX / 4.0, "ka {ka}: {top}");
        }
        assert!(value_exponent(&codes[1..], &gain, 0).is_err());
        assert!(value_exponent(&codes, &vec![f32::NAN; k], 0).is_err());
    }

    #[test]
    fn no_streams_a_norm_can_give_pass_the_bound_of_their_values() {
        let (n, k) = (6usize, 256usize);
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 7919) as f32 * 0.013).sin() * 0.02 * (1 + i / k) as f32).collect();
        let gains: Vec<Vec<f32>> = (0..4).map(|s| (0..k).map(|i| if (i + s) % 91 == 0 { -5.0 } else { 0.3 + ((i * s) % 5) as f32 * 0.2 }).collect()).collect();
        let gains: Vec<&[f32]> = gains.iter().map(Vec::as_slice).collect();
        let vs = bound_exponent(&w, &gains).unwrap();
        // every stream parallel to the row under its gains, all gates open: the largest value there is
        let top = w.chunks_exact(k).map(|row| {
            gains.iter().map(|g| {
                let dir: Vec<f32> = row.iter().zip(*g).map(|(w, g)| w * g).collect();
                let rms = (dir.iter().map(|x| x * x).sum::<f32>() / k as f32).sqrt();
                dir.iter().map(|d| d * d / rms).sum::<f32>()
            }).sum::<f32>() / 4.0
        }).fold(0f32, f32::max);
        assert!(top * 1.0625 * 1.0625 * 2f32.powi(vs) <= FP8_MAX && top * 2f32.powi(vs) > FP8_MAX / 4.0, "{top} {vs}");
        assert!(bound_exponent(&w[1..], &gains).is_err());
        assert!(bound_exponent(&w, &[&vec![f32::NAN; k]]).is_err() && bound_exponent(&w, &[]).is_err());
    }

    #[test]
    fn stored_values_leave_the_o_proj_input_as_it_was() {
        let kb = LayerKb { q: 7, k: 7, v: 6, gate: 8, o: 7, mlp_gate: 6, mlp_up: 6, mlp_down: 7 };
        let bf16 = layer_table(3, [-1, 2, 0, 3], kb).unwrap();
        for vs in [-12, -1, 0, 4] {
            let mut t = bf16;
            store_values(3, &mut t, vs).unwrap();
            assert_eq!(2.0 * t[sidx::V_STORE as usize] * t[sidx::AO as usize], bf16[sidx::AO as usize]);
            assert!((0..64).all(|i| i == sidx::AO as usize || i == sidx::V_STORE as usize || t[i] == bf16[i]));
        }
        assert!(store_values(3, &mut bf16.clone(), 200).is_err());
    }

    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|&x| ((x.to_bits() >> 16) as u16).to_le_bytes())
            .collect()
    }

    #[test]
    fn pow2_exponent_is_the_largest_unsaturated_power() {
        for amax in [1e-4f32, 0.0123, 0.5, 1.0, 1.875, 3.0, 240.0, 241.0, 1e4] {
            let k = pow2_exponent(amax);
            assert!(amax * 2f32.powi(k) <= FP8_MAX, "{amax}");
            assert!(amax * 2f32.powi(k + 1) > FP8_MAX, "{amax}");
        }
        assert_eq!(pow2_exponent(0.0), 0);
        assert_eq!(pow2_exponent(f32::NAN), 0);
    }

    #[test]
    fn quantize_pow2_round_trips_within_fp8_precision() {
        let vals: Vec<f32> = (0..300_000).map(|i| ((i as f32) * 0.37).sin() * 0.05).collect();
        let (w8, kb) = quantize_pow2(&bf16_bytes(&vals)).unwrap();
        assert_eq!(w8.len(), vals.len());
        assert_eq!(kb, pow2_exponent(0.05f32.max(vals.iter().fold(0f32, |m, v| m.max(v.abs())))));
        let inv = 2f32.powi(-kb);
        for (i, (&c, &x)) in w8.iter().zip(&vals).enumerate().step_by(97) {
            let xb = f32::from_bits(x.to_bits() & 0xFFFF_0000);
            let y = e4m3_to_f32(c) * inv;
            // e4m3: 3 mantissa bits -> relative error <= 2^-4 for normals, plus a subnormal floor.
            assert!((y - xb).abs() <= xb.abs() / 16.0 + 2f32.powi(-9) * inv, "{i}: {xb} vs {y}");
        }
        for bad in [[1.0, f32::NAN], [f32::NAN, 1.0], [f32::INFINITY, 1.0]] {
            assert!(quantize_pow2(&bf16_bytes(&bad.repeat(1 << 17))).is_err());
        }
    }

    #[test]
    fn layer_table_cancels_the_projection_factors() {
        let kb = LayerKb { q: 7, k: 7, v: 6, gate: 8, o: 7, mlp_gate: 6, mlp_up: 6, mlp_down: 7 };
        let t = layer_table(3, [-1, 2, 0, 3], kb).unwrap();
        assert_eq!(t[0], 0.5);
        // gate: (gate * 2^(ka_in + kb_gate)) * gs == gate
        assert_eq!(t[1] * 2f32.powi(-1 + 8), 1.0);
        // ao: (ao * 2^(ka_in + kb_v)) * cs_ao == ao * 2^k_ao
        assert_eq!(t[2] * 2f32.powi(-1 + 6), 4.0);
        assert_eq!(t[3], 1.0);
        assert_eq!(t[4] * 2f32.powi(6), 1.0);
        assert_eq!(t[5] * 2f32.powi(6), 8.0);
        assert!(t[6..].iter().all(|&x| x == 0.0));
        let bad = LayerKb { q: -5, ..kb };
        assert!(layer_table(3, [0, 0, 0, 0], bad).is_err());
        assert!(layer_table(3, [0, -20, 0, 0], kb).is_err());
    }

    /// Two checkpoints with one cache, and one whose weights were replaced in place: each gets the codes of
    /// its own weights, and what an older program left in the directory is neither used nor touched.
    #[test]
    fn a_cached_matrix_belongs_to_its_checkpoint() {
        let root = std::env::temp_dir().join(format!("gaudium-onescale-own-{}", std::process::id()));
        let cache = root.join("cache");
        let checkpoint = |name: &str, step: f32| {
            let (dir, src) = (root.join(name), bf16_bytes(&(0..64).map(|i| i as f32 * step).collect::<Vec<_>>()));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), "{}").unwrap();
            let header = r#"{"w":{"dtype":"BF16","shape":[4,16],"data_offsets":[0,128]}}"#;
            let file = [&(header.len() as u64).to_le_bytes()[..], header.as_bytes(), &src].concat();
            std::fs::write(dir.join("model.safetensors"), file).unwrap();
            (dir, src)
        };
        let load = |(dir, src): &(PathBuf, Vec<u8>)| {
            let own = cache_of(&cache, dir).unwrap();
            let (codes, kb) = load_matrix(Some(&own), "L0_q", 4, 16, || Ok(src.as_slice().into())).unwrap();
            let (want, exp) = quantize_pow2(src).unwrap();
            assert_eq!((codes.as_bytes(), kb), (&want[..], exp));
            matches!(codes, Codes::Mapped(_))
        };
        let (a, b) = (checkpoint("a", 0.01), checkpoint("b", -0.01));
        let (old, scale) = quantize_pow2(&bf16_bytes(&[0.25; 64])).unwrap();
        cache_store_fp8(&cache, "L0_q_onescale", &old, &[2f32.powi(-scale); 4]).unwrap();
        assert_eq!([load(&a), load(&b), load(&a), load(&b)], [false, false, true, true]);
        let a = checkpoint("a", 0.02);
        assert_eq!([load(&a), load(&b), load(&a)], [false, true, true]);
        assert_eq!(std::fs::read(cache.join("L0_q_onescale.w8")).unwrap(), old);
        // no checkpoint, no cache
        assert!(cache_of(&cache, &root).is_none());
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// A new folder says which checkpoint it is for. What was there before is never written to.
    #[test]
    fn a_new_folder_says_whose_it_is() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("gaudium-onescale-about-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let model = root.join("model");
        fs::create_dir_all(&model).unwrap();
        fs::write(model.join("config.json"), "{}").unwrap();
        fs::write(model.join("model.safetensors"), [1; 64]).unwrap();
        let files = |about: String| Fp8Files { act: Default::default(), cache: cache_of(&root.join("cache"), &model), about };
        let first = files(about(&model));
        let note = first.cache.as_ref().unwrap().join(ABOUT);
        first.label();
        let text = fs::read_to_string(&note).unwrap();
        let place = fs::canonicalize(&model).unwrap();
        assert!(text.contains(&format!("\n{}\n", place.display())) && text.contains("  model.safetensors\n") && text.contains(" 64  "), "{text}");
        // written once, and not into a folder that was there without it
        files("later".into()).label();
        assert_eq!(fs::read_to_string(&note).unwrap(), text);
        fs::remove_file(&note).unwrap();
        first.label();
        assert!(!note.exists() && first.cache.unwrap().is_dir());
        // no cache, or none that can be made: the load goes on
        Fp8Files { act: Default::default(), cache: None, about: String::new() }.label();
        Fp8Files { act: Default::default(), cache: Some(model.join("config.json/checkpoint")), about: String::new() }.label();
        fs::remove_dir_all(&root).unwrap();
    }

    /// A checkpoint's folder may have moved behind a link, and so may the whole cache. A link to anything else
    /// is not used: it could give a load the weights of another checkpoint.
    #[test]
    fn a_link_leads_only_to_the_folder_of_the_same_checkpoint() {
        use std::{fs, os::unix::fs::{symlink, PermissionsExt}};
        let root = std::env::temp_dir().join(format!("gaudium-onescale-links-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let checkpoint = |name: &str, byte: u8| {
            let dir = root.join(name);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("config.json"), "{}").unwrap();
            fs::write(dir.join("model.safetensors"), [byte; 64]).unwrap();
            dir
        };
        let (a, b) = (checkpoint("a", 1), checkpoint("b", 2));
        let (cache, away) = (root.join("cache"), fs::canonicalize(&root).unwrap().join("away"));
        fs::create_dir(&away).unwrap();
        let [own, other] = [&a, &b].map(|m| cache_of(&cache, m).unwrap());
        for dir in [&own, &other] {
            cache_store_fp8(dir, "L0_q_onescale", &[7; 64], &[0.5; 4]).unwrap();
        }
        // moved, with a link in its place
        let moved = away.join(own.file_name().unwrap());
        fs::rename(&own, &moved).unwrap();
        symlink(&moved, &own).unwrap();
        let used = cache_of(&cache, &a).unwrap();
        assert!(used == moved && cached(Some(&used), "L0_q", 4, 16));
        // the whole cache behind a link, as ever
        let link = root.join("link");
        symlink(&cache, &link).unwrap();
        assert_eq!([cache_of(&link, &a), cache_of(&link, &b)], [Some(moved.clone()), Some(link.join(other.file_name().unwrap()))]);
        // the folder of another checkpoint, one with a name of its own, a file, and nothing
        fs::write(away.join("file"), "mine").unwrap();
        for to in [&other, &away, &away.join("file"), &away.join("gone")] {
            fs::remove_file(&own).unwrap();
            symlink(to, &own).unwrap();
            assert_eq!(cache_of(&cache, &a), None, "{}", to.display());
        }
        // a matrix that is a link, in the folder itself and behind a link
        fs::remove_file(&own).unwrap();
        symlink(&moved, &own).unwrap();
        for file in ["L0_q_onescale.w8", "L0_q_onescale.scale"] {
            for (dir, model) in [(&moved, &a), (&other, &b)] {
                let (file, kept) = (dir.join(file), away.join("kept"));
                fs::rename(&file, &kept).unwrap();
                symlink(&kept, &file).unwrap();
                assert_eq!(cache_of(&cache, model), None);
                // (also when the folder does not show it; a test run by root sees it all the same)
                fs::set_permissions(dir, fs::Permissions::from_mode(0o111)).unwrap();
                assert_eq!(cache_of(&cache, model), None);
                fs::set_permissions(dir, fs::Permissions::from_mode(0o755)).unwrap();
                fs::rename(&kept, &file).unwrap();
                assert!(cache_of(&cache, model).is_some());
            }
        }
        // what is no folder cannot be looked through; where there is nothing yet, a load makes one
        fs::remove_dir_all(&other).unwrap();
        assert_eq!(cache_of(&cache, &b), Some(other.clone()));
        fs::write(&other, "mine").unwrap();
        assert_eq!(cache_of(&cache, &b), None);
        fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_cached_matrix_is_the_quantised_one() {
        let dir = std::env::temp_dir().join(format!("gaudium-onescale-{}", std::process::id()));
        let vals: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.013).collect();
        let src = bf16_bytes(&vals);
        let (want, kb) = quantize_pow2(&src).unwrap();
        for hit in [false, true] {
            let (codes, k) = load_matrix(Some(&dir), "L0_q", 4, 16, || Ok(src.as_slice().into())).unwrap();
            assert_eq!(matches!(codes, Codes::Mapped(_)), hit);
            assert_eq!((codes.as_bytes(), k), (&want[..], kb));
        }
        // a directory that takes no file costs nothing but the conversion
        let none = dir.join("L0_q_onescale.w8");
        assert!(matches!(load_matrix(Some(&none), "L0_q", 4, 16, || Ok(src.as_slice().into())), Ok((Codes::Owned(c), _)) if c == want));
        // Another shape, or per-row scales under the entry's name, is never used as one scale.
        assert!(load_matrix(None, "L0_q", 4, 15, || Ok(src.as_slice().into())).is_err());
        cache_store_fp8(&dir, "L1_q_onescale", &want, &[0.5, 0.5, 0.25, 0.5]).unwrap();
        assert!(load_matrix(Some(&dir), "L1_q", 4, 16, || Ok(src.as_slice().into())).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(one_exponent(&[0.125; 3]), Some(3));
        assert_eq!(one_exponent(&[4.0]), Some(-2));
        assert_eq!(one_exponent(&[0.3; 3]), None);
        assert_eq!(one_exponent(&[]), None);
    }
}

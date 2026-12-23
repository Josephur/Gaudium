//! Model-byte adapters. Reuse the standard loader's activation scales,
//! per-channel weight tables, vocabulary map, and serial table cache.
use super::{
    layout::{Feed, Layout},
    Error, ModelSpec, Result,
};
use crate::engine::{
    fp8_pack::ExtPacker,
    packer::WeightPacker,
    qwen3::spec::dspine::{self, DSpine},
    step_opts::StepOpts,
};
use crate::safetensors::SafetensorsStore;
use crate::synapse::upload::ChunkHeads;
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    path::Path,
    time::Instant,
};

// The target's first RMSNorm rounds the incremented BF16 weight before
// the product. A later add+norm takes its own unmodified coefficient.
// TODO(rusty-bends-overhaul): only the single-use L0 target weight folds.
fn offset_scale(bytes: &[u8], width: u64) -> Result<Vec<u8>> {
    if bytes.len() as u64 != width {
        return Err("invalid input norm width".into());
    }
    let mut out = Vec::with_capacity(bytes.len());
    for word in bytes.chunks_exact(2) {
        let x = crate::fp8::bf16_to_f32(u16::from_le_bytes(word.try_into()?));
        if !x.is_finite() {
            return Err("nonfinite input norm coefficient".into());
        }
        out.extend_from_slice(&crate::fp8::f32_to_bf16_rne(1.0 + x).to_le_bytes())
    }
    Ok(out)
}

// TODO(rusty-bends-overhaul): the Kn adapter permutes complete elements,
// preserves every row and has exactly the same span as the Nk source.
fn pack_kn(src: &[u8], k: usize, n: usize) -> Result<Vec<u8>> {
    if k == 0 || n == 0 || k.checked_mul(n).and_then(|z| z.checked_mul(2)) != Some(src.len()) {
        return Err("invalid packed BF16 matrix".into());
    }
    let mut out = vec![0u8; src.len()];
    for j in (0..k).step_by(64) {
        for i in 0..n {
            for p in j..(j + 64).min(k) {
                let a = (i * k + p) * 2;
                let b = (p * n + i) * 2;
                out[b..b + 2].copy_from_slice(&src[a..a + 2]);
            }
        }
    }
    Ok(out)
}
fn channel(data: &[u8]) -> Result<Vec<f32>> {
    if data.is_empty() || data.len() % 4 != 0 {
        return Err("invalid scale length".into());
    }
    data.chunks_exact(4)
        .map(|b| {
            let x = f32::from_le_bytes(b.try_into()?);
            if !x.is_normal() || x <= 0.0 || x.to_bits() & 0x7fffff != 0 {
                return Err(format!("non-binary scale: {x}").into());
            }
            Ok(x)
        })
        .collect()
}
fn encode(clones: impl Iterator<Item = f32>) -> Result<Vec<u8>> {
    let mut out = vec![];
    for x in clones {
        let v = x.to_bits();
        if !x.is_normal() || x <= 0.0 || v & 0x7fffff != 0 {
            return Err("unrepresentable FP8 scale".into());
        }
        out.extend_from_slice(&((v >> 16) as u16).to_le_bytes())
    }
    Ok(out)
}

pub(super) struct Weights<'a> {
    pub live: &'a crate::live_report::LiveReporter,
    pub model: &'a Path,
    /// The DSpine checkpoint. A DFusion seed has none and uploads the
    /// target alone.
    pub draft: Option<&'a Path>,
    pub act: &'a Path,
    pub quant: Option<&'a Path>,
    pub cache: Option<&'a Path>,
    /// The positions of the load, and its context.
    pub rope: (&'a crate::engine::rope::RopePlan, u64),
    pub verbose: bool,
}
struct Uploader<'a> {
    progress: crate::live_report::WeightUpload<'a>,
    lease: &'a crate::engine::qwen4::direct::device::Lease,
    layout: &'a Layout,
    slab: ResidentBuffer,
    session: &'a mut DagSession,
    pending: BTreeSet<String>,
    copies: BTreeMap<String, Vec<f32>>,
    scales: BTreeSet<String>,
    written: u64,
    /// The model's norm weights are offsets from one (`ModelSpec::norm_plus1`).
    offset: bool,
    reader: super::checkpoint::Reader,
}
impl Uploader<'_> {
    fn put(&mut self, name: &str, data: &[u8]) -> Result<()> {
        self.with_heads(name, data, None)
    }
    fn with_heads(
        &mut self,
        name: &str,
        data: &[u8],
        heads: Option<&mut ChunkHeads>,
    ) -> Result<()> {
        let f = self
            .layout
            .fields
            .get(name)
            .ok_or_else(|| format!("missing packed field {name}"))?;
        if !self.pending.remove(name)
            || f.bytes != data.len() as u64
            || f.offset + f.bytes > self.layout.weight_bytes
        {
            return Err(format!(
                "upload {name}: got {} need {}, not fresh or outside weights",
                data.len(),
                f.bytes
            )
            .into());
        }
        if self.scales.contains(name) {
            self.copies.insert(
                name.into(),
                channel(data).map_err(|e| format!("{name}: {e}"))?,
            );
        }
        let converted = if name == "L0_w_in" && self.offset {
            Some(offset_scale(data, self.layout.hidden_row())?)
        } else if let Some(&(k, n)) = self.layout.kn.get(name) {
            Some(pack_kn(data, k as usize, n as usize)?)
        } else {
            None
        };
        let payload = converted.as_deref().unwrap_or(data);
        self.transfer(name, f.offset, payload, heads)?;
        self.written += f.bytes;
        Ok(())
    }
    fn transfer(
        &mut self,
        name: &str,
        base: u64,
        data: &[u8],
        heads: Option<&mut ChunkHeads>,
    ) -> Result<()> {
        self.lease.before_program()?;
        self.reader.send(data, heads, |offset, chunk| {
            let cursor = base.checked_add(offset).ok_or("weight offset overflow")?;
            self.lease.before_program()?;
            self.session
                .upload_range(self.slab, cursor, chunk)
                .map_err(|e| format!("upload {name} at {cursor}: {e}"))?;
            self.progress.completed(chunk.len());
            Ok(())
        })
    }
    // TODO(rusty-bends-overhaul): the two projections occupy one whole
    // checkpoint-backed weight in order, with no transform or padding.
    fn concat(&mut self, name: &str, parts: &[&[u8]]) -> Result<()> {
        let f = self
            .layout
            .fields
            .get(name)
            .ok_or("missing concatenated weight")?;
        let bytes = parts
            .iter()
            .try_fold(0u64, |n, b| n.checked_add(b.len() as u64));
        if !name.ends_with("_W_qkvz")
            || self.scales.contains(name)
            || parts.len() != 2
            || parts.iter().any(|b| b.is_empty())
            || bytes != Some(f.bytes)
            || f.offset
                .checked_add(f.bytes)
                .is_none_or(|n| n > self.layout.weight_bytes)
            || !self.pending.remove(name)
        {
            return Err(format!("invalid Direct split input {name}").into());
        }
        let mut cursor = f.offset;
        for part in parts {
            self.transfer(name, cursor, part, None)?;
            cursor += part.len() as u64
        }
        self.written += f.bytes;
        Ok(())
    }
    fn derived(&mut self) -> Result<()> {
        let get = |k: &str| {
            self.copies
                .get(k)
                .map(Vec::as_slice)
                .ok_or_else(|| Error::from(format!("missing scale: {k}")))
        };
        let mut values = vec![];
        for (name, feed) in &self.layout.constants {
            let bytes = match feed {
                Feed::Cast { scale, lanes } => {
                    let &[x] = get(scale)? else {
                        return Err("activation scale rank".into());
                    };
                    encode(std::iter::repeat_n(x, *lanes as usize))?
                }
                Feed::Channel { input, columns } => {
                    let &[x] = get(input)? else {
                        return Err("activation inverse rank".into());
                    };
                    encode(get(columns)?.iter().map(|s| s * x))?
                }
                Feed::Plain => continue,
            };
            values.push((name, bytes));
        }
        for (name, bytes) in values {
            self.put(name, &bytes)?;
        }
        if let Some(k) = self.pending.first() {
            return Err(format!("uninitialized weight {k}").into());
        }
        Ok(())
    }
}

impl Weights<'_> {
    pub(super) fn upload(
        &self,
        s: &mut DagSession,
        slab: ResidentBuffer,
        l: &Layout,
        spec: &ModelSpec,
        lease: &crate::engine::qwen4::direct::device::Lease,
    ) -> Result<()> {
        let begin = Instant::now();
        let spec = &super::emitted(spec);
        let store = SafetensorsStore::open(self.model)?;
        if self.draft.is_some() == l.seed {
            return Err("Direct layout and drafter checkpoint disagree".into());
        }
        let mut draft = match self.draft {
            Some(path) => {
                let mut draft = DSpine::open(path, spec)?;
                let opt = StepOpts {
                    draft_fp8: Some(spec.fp8_weights),
                    ..StepOpts::default()
                };
                let conf = draft.configure(spec, path, &opt)?;
                super::plan_context(&mut draft.cfg, l.program())?;
                if draft.cfg.fp8 != spec.fp8_weights
                    || draft.cfg.fp8_head != spec.fp8_weights
                    || draft.cfg.nvd != if spec.fp8_weights { spec.vocab } else { 0 }
                {
                    return Err("incompatible drafter precisions".into());
                }
                if self.verbose {
                    eprintln!("[gaudium] Direct DSpine: {conf}");
                }
                Some(draft)
            }
            None => None,
        };
        let scales = if spec.fp8_weights {
            crate::fp8::load_act_scales(self.act)?
        } else {
            BTreeMap::new()
        };
        let ext = ExtPacker::new(&store, spec, scales, self.quant.map(Path::to_path_buf));
        let mut packer = WeightPacker::new(&store, spec);
        packer.ext = Some(&ext);
        // FP8 K/V: the keys and queries take their scales from the layer's norm weights. The
        // values take none (V / 2, as the retained FP8 copy of a BF16 cache).
        packer.kv8 = l.kv8().then_some(&crate::engine::qwen3::kv8::Kv8Tables::QkOnly);
        // TODO(rusty-bends-overhaul): the FP8 key and query scales leave room for the gain of
        // every form of positions a request of this load can take.
        let (rope, ctx) = self.rope;
        packer.rope_gain = rope.gain(ctx);
        let ropes = crate::engine::packer::rope_tables(rope.rope(crate::engine::rope::Positions::Native), l.program() as usize);
        let mut up = Uploader {
            progress: self.live.weight_upload(),
            lease,
            layout: l,
            slab,
            session: s,
            pending: l.constants.keys().cloned().collect(),
            copies: BTreeMap::new(),
            scales: BTreeSet::new(),
            written: 0,
            offset: spec.norm_plus1,
            reader: Default::default(),
        };
        let mut weights = BTreeMap::new();
        for (name, feed) in &l.constants {
            match feed {
                Feed::Cast { scale, .. } => {
                    up.scales.insert(scale.clone());
                }
                Feed::Channel { input, columns } => {
                    up.scales.extend([input.clone(), columns.clone()]);
                }
                Feed::Plain => {
                    weights.insert(name.clone(), l.fields[name].bytes);
                }
            }
        }
        let mut heads = None;
        for name in weights.keys() {
            if dspine::is_drafter_weight(name) {
                // TODO(rusty-bends-overhaul): a seed never reads a drafter weight.
                if draft.is_none() {
                    return Err(format!("drafter weight {name} in a DFusion seed layout").into());
                }
                continue;
            }
            if !spec.fp8_weights && name.ends_with("_W_qkvz") {
                if let Some(parts) = packer.concat_parts(name)? {
                    up.concat(name, &parts)?;
                    continue;
                }
            }
            let data = match name.as_str() {
                "rope_c" => Cow::Borrowed(ropes.0.as_slice()),
                "rope_s" => Cow::Borrowed(ropes.1.as_slice()),
                _ => packer
                    .pack_weight(name)
                    .map_err(|e| format!("target weight {name}: {e}"))?,
            };
            if draft.is_some()
                && name == dspine::lm_heads_source(spec)
                && matches!(data, Cow::Borrowed(_))
            {
                let mut tap = ChunkHeads::new(&data, dspine::LM_HEADS_STEP, dspine::LM_HEADS_WIDTH);
                up.with_heads(name, &data, Some(&mut tap))?;
                if tap.complete() {
                    heads = Some(tap)
                }
            } else {
                up.put(name, &data)?;
            }
        }
        if self.verbose {
            eprintln!(
                "[gaudium] Direct DSpine: target bytes={} time={:.3}",
                up.written,
                begin.elapsed().as_secs_f64()
            );
        }
        if let Some(draft) = draft.as_mut() {
            self.live
                .set_phase("loading", "preparing the DSpine drafter");
            draft.stream_weights(
                spec,
                &packer,
                self.cache,
                &weights,
                l.program(),
                self.verbose,
                heads.as_ref(),
                |name, data| up.put(name, data).map_err(|e| e.to_string()),
            )?;
        }
        up.derived()?;
        if self.verbose {
            eprintln!("[gaudium] Direct DSpine: complete bytes={} time={:.3} direct_bytes={} read_s={:.3} upload_s={:.3} read_fallback={}",up.written,begin.elapsed().as_secs_f64(),up.reader.read,up.reader.read_s,up.reader.upload_s,up.reader.failed);
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn transpose_kn_tail_and_scale() {
        let data: Vec<u8> = (0..65 * 7).flat_map(|q| (q as u16).to_le_bytes()).collect();
        let flipped = pack_kn(&data, 65, 7).unwrap();
        assert_eq!(pack_kn(&flipped, 7, 65).unwrap(), data);
        assert!(pack_kn(&data, 65, 8).is_err());
        assert!(pack_kn(&data, usize::MAX, 2).is_err());
        assert!(channel(&3f32.to_le_bytes()).is_err());
        assert!(encode([0.0, f32::NAN].into_iter()).is_err());
        assert_eq!(encode([2.0].into_iter()).unwrap(), 0x4000u16.to_le_bytes());
    }
}

#[test]
fn input_scale_rounds_once_before_the_product() {
    let mut b = vec![0u8; 10240];
    for (i, (w, _)) in [(0x3b80u16, 0x3f80u16), (0x3c40, 0x3f82), (0xbf80, 0)]
        .iter()
        .enumerate()
    {
        b[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
    }
    let result = offset_scale(&b, 10240).unwrap();
    assert_eq!(&result[..6], &[0x80, 0x3f, 0x82, 0x3f, 0, 0]);
    assert!(offset_scale(&b[2..], 10240).is_err());
    b[1] = 0x7f;
    assert!(offset_scale(&b, 10240).is_err());
}

/// The products decide which weights go to the card transposed. For the 27B those are the ones a
/// list named before, at every precision and context.
#[test]
fn the_27b_transposes_the_weights_it_always_did() -> Result<()> {
    let listed = |name: &str| match name {
        n if n.starts_with('L') && n.ends_with("_W_ba") => Some((5120, 128)),
        "ds_PW" => Some((1024, 1536)),
        n if n.strip_prefix("ds_W").is_some_and(|x| matches!(x, "0" | "1" | "2" | "3" | "4")) => Some((512, 5120)),
        _ => None,
    };
    for fp8 in [false, true] {
        for long in [false, true] {
            let (s, mut d) = super::tests::model(fp8);
            if long {
                super::plan_context(&mut d, super::LONG)?;
            }
            let l = Layout::plan(&super::graphs(&s, &d), true)?;
            let want: BTreeMap<_, _> = l.fields.keys().filter_map(|n| Some((n.clone(), listed(n)?))).collect();
            assert!(want.len() > 6);
            assert_eq!(l.kn, want, "fp8={fp8} long={long}");
        }
    }
    Ok(())
}

//! Model-byte adapters. Reuse the standard loader's activation scales,
//! per-channel weight tables, vocabulary map, and serial table cache.
use super::{
    layout::{Feed, Layout},
    ModelSpec, Result,
};
use crate::engine::{
    direct_fp8,
    direct_load::{packing::read, Bank, Card, Link, Pool},
    fp8_pack::ExtPacker,
    packer::WeightPacker,
    qwen3::{direct::Drafter, spec::{dflash2::{self, DFlash2}, dspine::{self, DSpine}}},
    step_opts::StepOpts,
};
use crate::synapse::upload::ChunkHeads;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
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

pub(super) struct Weights<'a> {
    pub live: &'a crate::live_report::LiveReporter,
    pub model: &'a Path,
    /// The drafter's checkpoint. A DFusion seed has none and uploads the
    /// target alone.
    pub draft: Option<(&'a Path, &'a Drafter)>,
    /// The drafter's activation table, where one was named.
    pub draft_act: Option<&'a Path>,
    pub act: &'a Path,
    pub quant: Option<&'a Path>,
    pub cache: Option<&'a Path>,
    /// The positions of the load, and its context.
    pub rope: (&'a crate::engine::rope::RopePlan, u64),
    pub verbose: bool,
}
/// Names the weights of a layout, each once.
struct Uploader<'p, 'env> {
    pool: &'p Pool<'p, 'env>,
    layout: &'env Layout,
    slab: Span,
    pending: BTreeSet<String>,
    copies: BTreeMap<String, Vec<f32>>,
    scales: BTreeSet<String>,
    written: u64,
    /// The model's norm weights are offsets from one (`ModelSpec::norm_plus1`).
    offset: bool,
}
impl<'env> Uploader<'_, 'env> {
    /// The place of a weight that was not named before.
    fn place(&mut self, name: &str, bytes: u64) -> Result<Span> {
        let f = self.layout.fields.get(name).ok_or_else(|| format!("missing packed field {name}"))?;
        let inside = f.offset.checked_add(f.bytes).is_some_and(|end| end <= self.layout.weight_bytes);
        if f.bytes != bytes || !inside || !self.pending.remove(name) {
            return Err(format!("upload {name}: got {bytes} need {}, not fresh or outside weights", f.bytes).into());
        }
        self.written += f.bytes;
        Ok(self.slab.subspan(f.offset, f.bytes)?)
    }
    fn put(&mut self, name: &str, data: Cow<'env, [u8]>) -> Result<()> {
        let dst = self.place(name, data.len() as u64)?;
        if self.scales.contains(name) {
            self.copies.insert(
                name.into(),
                direct_fp8::scales(&data).map_err(|e| format!("{name}: {e}"))?,
            );
        }
        if name == "L0_w_in" && self.offset {
            self.pool.copy(name, dst, offset_scale(&data, self.layout.hidden_row())?)
        } else if let Some(&(k, n)) = self.layout.kn.get(name) {
            self.pool.pack_kn(name, dst, data, Bank { k: k as usize, n: n as usize, count: 1, code: 2 }, |_| Ok(()))
        } else if let Some(b) = self.layout.banks.get(name) {
            self.pool.pack_kn(name, dst, data, Bank { k: b.k, n: b.n, count: b.count, code: b.code }, |_| Ok(()))
        } else {
            self.pool.copy(name, dst, data)
        }
    }
    /// [`Self::put`] for bytes that do not outlive the call.
    fn put_now(&mut self, name: &str, data: &[u8]) -> Result<()> {
        if self.scales.contains(name) || self.layout.kn.contains_key(name) || self.layout.banks.contains_key(name) {
            return self.put(name, Cow::Owned(data.to_vec()));
        }
        let dst = self.place(name, data.len() as u64)?;
        self.pool.copy_now(name, dst, data)
    }
    /// [`Self::put`] of a matrix that goes up as it is, with the first bytes of its chunks. Waits
    /// until they are taken.
    // TODO(rusty-bends-overhaul): every head comes from the bytes that went up, each chunk once.
    fn put_sampled(&mut self, name: &str, data: &'env [u8]) -> Result<ChunkHeads> {
        const STEP: usize = dspine::LM_HEADS_STEP;
        const WIDTH: usize = dspine::LM_HEADS_WIDTH;
        let dst = self.place(name, data.len() as u64)?;
        let (taken, heads) = std::sync::mpsc::channel();
        self.pool.pack(name, dst, STEP, move |at, out| {
            read(&data[at..][..out.len()], out);
            let heads: Vec<u8> = out.chunks(STEP).flat_map(|c| &c[..c.len().min(WIDTH)]).copied().collect();
            taken.send((at, heads)).map_err(|e| e.to_string())
        })?;
        let mut parts: Vec<(usize, Vec<u8>)> = heads.iter().collect();
        parts.sort_unstable_by_key(|p| p.0);
        let heads = parts.into_iter().flat_map(|p| p.1).collect();
        ChunkHeads::taken(data, STEP, WIDTH, heads).ok_or_else(|| format!("{name} was not read whole").into())
    }
    // TODO(rusty-bends-overhaul): the two projections occupy one whole
    // checkpoint-backed weight in order, with no transform or padding.
    fn concat(&mut self, name: &str, parts: &[&'env [u8]]) -> Result<()> {
        if !name.ends_with("_W_qkvz") || self.scales.contains(name) || parts.len() != 2 || parts.iter().any(|b| b.is_empty()) {
            return Err(format!("invalid Direct split input {name}").into());
        }
        let dst = self.place(name, parts.iter().map(|b| b.len() as u64).sum())?;
        let mut at = 0;
        for &part in parts {
            self.pool.copy(name, dst.subspan(at, part.len() as u64)?, part)?;
            at += part.len() as u64;
        }
        Ok(())
    }
    fn derived(&mut self) -> Result<()> {
        let get = |k: &str| {
            self.copies
                .get(k)
                .map(Vec::as_slice)
                .ok_or_else(|| format!("missing scale: {k}"))
        };
        let mut values = vec![];
        for (name, feed) in &self.layout.constants {
            let bytes = match feed {
                Feed::Derived(d) => d.bytes(get)?,
                Feed::Plain => continue,
            };
            values.push((name, bytes));
        }
        for (name, bytes) in values {
            self.put(name, Cow::Owned(bytes))?;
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
        let place = slab.span();
        Card { session: s, buffers: &[slab], lease: Some(lease), live: self.live }.load(|link| self.pack(place, l, spec, link))
    }

    fn pack(&self, slab: Span, l: &Layout, spec: &ModelSpec, link: &Link) -> Result<()> {
        let begin = Instant::now();
        let source = self.draft.map_or("K=0", |(_, d)| d.name());
        let spec = &super::emitted(spec);
        let store = crate::engine::qwen3::open_weights(self.model, None, self.verbose)?;
        if self.draft.is_some() == l.seed {
            return Err("Direct layout and drafter checkpoint disagree".into());
        }
        let mut draft = match self.draft {
            Some((path, Drafter::DSpine(dc))) => {
                let mut draft = DSpine::open(path, spec)?;
                let opt = StepOpts {
                    draft_fp8: Some(dc.fp8),
                    draft_fp8_act: self.draft_act.map(Path::to_path_buf),
                    ..StepOpts::default()
                };
                let conf = draft.configure(spec, path, &opt)?;
                if (draft.cfg.fp8, draft.cfg.fp8_head, draft.cfg.nvd) != (dc.fp8, dc.fp8_head, dc.nvd) {
                    return Err("incompatible drafter precisions".into());
                }
                if self.verbose {
                    eprintln!("[gaudium] Direct DSpine: {conf}");
                }
                Some(draft)
            }
            _ => None,
        };
        let scales = if spec.fp8_weights {
            crate::fp8::load_act_sites(self.act)?.0
        } else {
            BTreeMap::new()
        };
        let ext = ExtPacker::new(&store, spec, scales, self.quant.map(Path::to_path_buf)).with_fp8_experts();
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
        let blocks = match self.draft {
            Some((path, Drafter::DFlash2(_))) => Some(DFlash2::open(path, spec)?),
            _ => None,
        };
        link.pool(|pool| {
            let mut up = Uploader {
                pool,
                layout: l,
                slab,
                pending: l.constants.keys().cloned().collect(),
                copies: BTreeMap::new(),
                scales: BTreeSet::new(),
                written: 0,
                offset: spec.norm_plus1,
            };
            let mut weights = BTreeMap::new();
            for (name, feed) in &l.constants {
                match feed {
                    Feed::Derived(d) => {
                        up.scales.extend(d.sources().into_iter().map(str::to_owned));
                    }
                    Feed::Plain => {
                        weights.insert(name.clone(), l.fields[name].bytes);
                    }
                }
            }
            let mut heads = None;
            for name in weights.keys() {
                if dspine::is_drafter_weight(name) || dflash2::is_drafter_weight(name) {
                    // TODO(rusty-bends-overhaul): a seed never reads a drafter weight.
                    if self.draft.is_none() {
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
                match data {
                    Cow::Borrowed(bytes) if draft.is_some() && name == dspine::lm_heads_source(spec) => {
                        heads = Some(up.put_sampled(name, bytes)?);
                    }
                    data => up.put(name, data)?,
                }
            }
            if self.verbose {
                eprintln!(
                    "[gaudium] Direct {source}: target bytes={} time={:.3}",
                    up.written,
                    begin.elapsed().as_secs_f64()
                );
            }
            if let Some(draft) = draft.as_mut() {
                draft.stream_weights(
                    spec,
                    &packer,
                    self.cache,
                    &weights,
                    l.program(),
                    self.verbose,
                    heads.as_ref(),
                    |name, data| up.put_now(name, data).map_err(|e| e.to_string()),
                )?;
            }
            if let Some(blocks) = &blocks {
                for name in weights.keys().filter(|n| dflash2::is_drafter_weight(n)) {
                    up.put(name, blocks.pack(name, l.program())?)?;
                }
            }
            up.derived()?;
            if self.verbose {
                eprintln!("[gaudium] Direct {source}: complete bytes={} time={:.3}", up.written, begin.elapsed().as_secs_f64());
            }
            Ok(())
        })
    }
}
#[cfg(test)]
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

/// The packer gives every weight of the 35B's layout at the size the layout keeps for it, in both
/// precisions: one recurrent layer, one attention layer and what no layer owns.
#[test]
#[ignore = "requires the Qwen3.6-35B-A3B checkpoint in GAUDIUM_MODEL, no card"]
fn the_35b_packs_the_weights_of_its_layout() -> Result<()> {
    use crate::fp8::ActScale;
    let model = std::path::PathBuf::from(std::env::var("GAUDIUM_MODEL")?);
    let store = crate::engine::qwen3::open_weights(&model, None, false)?;
    for fp8 in [false, true] {
        let spec = super::emitted(&super::tests::model_35b(fp8));
        let l = Layout::plan_seed_ctx(&super::seed_graphs(&spec, super::program_context(262_144)), true, 262_144, false)?;
        let sites = (0..spec.n_layers).flat_map(|l| ["h", "core", "h2", "ms"].map(|s| (format!("L{l}_{s}"), ActScale { k: 1, amax: 20.0, rms: 1.0 })));
        let ext = ExtPacker::new(&store, &spec, sites.collect(), None).with_fp8_experts();
        let mut packer = WeightPacker::new(&store, &spec);
        packer.ext = Some(&ext);
        let own = |name: &str| super::layout::layer(name).is_none_or(|l| matches!(l, 0 | 3));
        let (mut copies, mut sources, mut count) = (BTreeMap::new(), BTreeSet::new(), 0);
        for (name, feed) in &l.constants {
            match feed {
                Feed::Derived(d) if own(name) => sources.extend(d.sources().into_iter().map(str::to_owned)),
                _ => (),
            }
        }
        for (name, feed) in l.constants.iter().filter(|(n, _)| (own(n) || sources.contains(*n)) && !n.starts_with("rope_")) {
            if matches!(feed, Feed::Plain) {
                let start = Instant::now();
                let data = packer.pack_weight(name).map_err(|e| format!("{name}: {e}"))?;
                assert_eq!(data.len() as u64, l.fields[name].bytes, "{name} fp8={fp8}");
                if let Some(b) = l.banks.get(name) {
                    let took = start.elapsed();
                    let bank = Bank { k: b.k, n: b.n, count: b.count, code: b.code };
                    bank.rows(&data, 0, &mut vec![0; data.len()]);
                    eprintln!("fp8={fp8} {name}: {} MiB in {took:.2?}, {:.2?} with its transposition", data.len() >> 20, start.elapsed());
                }
                if sources.contains(name) {
                    copies.insert(name.clone(), direct_fp8::scales(&data)?);
                }
                count += 1;
            }
        }
        for (name, feed) in l.constants.iter().filter(|(n, _)| own(n)) {
            if let Feed::Derived(d) = feed {
                let bytes = d.bytes(|k| copies.get(k).map(Vec::as_slice).ok_or_else(|| format!("missing scale: {k}")))?;
                assert_eq!(bytes.len() as u64, l.fields[name].bytes, "{name}");
                count += 1;
            }
        }
        eprintln!("fp8={fp8}: {count} weights");
    }
    Ok(())
}

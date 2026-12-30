//! The list of the compressed matrices of a stage, and where each lies.
//!
//! One ordered manifest for admission, cache preparation, resident spans and logical B views.
use super::super::stage_loader::*;
use super::*;
use crate::engine::nemochonk::{
    experts::weights::{DenseFfnWeightsPlan, MoeWeightsPlan},
    spec::{BlockSpec, FfnSpec, LinearWeightSpec, MixerSpec},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Entry {
    pub source: Vec<TensorSpec>,
    pub tensor: TensorSpec,
    pub dst: SpanSlice,
    pub part: usize,
    pub raw: bool,
}

impl Entry {
    // TODO(rusty-bends-overhaul): source slices concatenate in checkpoint order, followed by exactly the admitted zero padding.
    pub(in crate::engine::nemochonk::cards) fn raw_parts(
        &self,
        mut emit: impl FnMut(&TensorSpec, SpanSlice) -> Result<(), String>,
    ) -> Result<SpanSlice, String> {
        if !self.raw || self.source.is_empty() || self.tensor.bytes().map_err(|e| e.to_string())? != self.dst.bytes {
            return Err("invalid raw trunk entry".into());
        }
        let mut offset = 0;
        for src in &self.source {
            let bytes = src.bytes().map_err(|e| e.to_string())?;
            if bytes > self.dst.bytes - offset {
                return Err("raw trunk source overrun".into());
            }
            emit(src, SpanSlice { offset, bytes })?;
            offset += bytes;
        }
        Ok(SpanSlice { offset, bytes: self.dst.bytes - offset })
    }
}

struct Layout<'a> {
    spec: &'a NemoChonkSpec,
    cur: LayoutCursor,
    base: u64,
    logical: bool,
    speed: bool,
    entries: &'a mut Vec<Entry>,
    end: u64,
}

impl Layout<'_> {
    fn raw(&mut self, slices: &mut [&mut SpanSlice]) -> Result<(), String> {
        for s in slices {
            keep(&mut self.cur, s)?;
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): a logical B span starts at its physical slab, with identical full K and exactly the admitted padded N.
    fn matrix(&mut self, dst: &mut SpanSlice, sources: &[&LinearWeightSpec], part: usize) -> Result<(), String> {
        let mut tensor = sources[0].weight.clone();
        let (_, k) = dimensions(&tensor)?;
        let mut rows = 0u32;
        // Companion scales belong to the FP8 path. The BF16 path reads the original words.
        for s in sources {
            let (n, cols) = dimensions(&s.weight)?;
            if cols != k {
                return Err(format!("invalid trunk source {}", s.weight.name));
            }
            rows = rows.checked_add(n).ok_or("trunk rows")?;
        }
        let n = rows.max(128);
        if dst.bytes != 2 * u64::from(n) * u64::from(k) {
            return Err(format!("unexpected shape for {}", tensor.name));
        }
        let raw = dst.bytes;
        if sources.len() > 1 {
            tensor.name = sources
                .iter()
                .map(|s| s.weight.name.as_str())
                .collect::<Vec<_>>()
                .join("+");
        }
        tensor.shape[0] = n.into();
        let (bytes, keep) = match size(self.spec, &tensor)? {
            Some((reserved, traffic)) if self.speed && !policy::profitable(n, k, reserved, traffic)? => (raw, true),
            Some((reserved, _)) => (reserved, false),
            None if self.speed => return Err("LBF16 speed needs audited matrix sizes".into()),
            None => (slab(n, k)?, false),
        };
        place(&mut self.cur, dst, bytes)?;
        let offset = self.base.checked_add(dst.offset).ok_or("trunk offset")?;
        self.entries.push(Entry {
            tensor,
            source: sources.iter().map(|s| s.weight.clone()).collect(),
            dst: SpanSlice {
                offset,
                bytes: dst.bytes,
            },
            part,
            raw: keep,
        });
        if self.logical {
            dst.bytes = raw;
        }
        self.end = self.end.max(dst.offset.checked_add(dst.bytes).ok_or("trunk end")?);
        Ok(())
    }

    fn size(&self) -> u64 {
        self.end.max(self.cur.total_bytes())
    }
}

fn layout<'a>(spec: &'a NemoChonkSpec, base: u64, logical: bool, speed: bool, entries: &'a mut Vec<Entry>) -> Layout<'a> {
    Layout {
        spec,
        cur: LayoutCursor::new(),
        base,
        logical,
        speed,
        entries,
        end: 0,
    }
}

// TODO(rusty-bends-overhaul): only physical sizes advance the arena cursor. Expanded views exist only while lowering a checked plan.
pub(in crate::engine::nemochonk::cards) fn block(
    spec: &NemoChonkSpec,
    b: &BlockSpec,
    policy: policy::Selection,
    cur: &mut LayoutCursor,
    entries: &mut Vec<Entry>,
    logical: bool,
) -> Result<StageBlockPlan, String> {
    let mut l = layout(spec, cur.total_bytes(), logical, policy.speed, entries);
    let mixer = match &b.mixer {
        MixerSpec::Gdp(t) => {
            let mut p = GdpWeightsPlan::from_block(spec, b)?;
            l.raw(&mut [
                &mut p.mixer_read_logit,
                &mut p.mixer_norm_w,
                &mut p.mixer_write_logit,
                &mut p.mixer_retention_logit,
            ])?;
            l.matrix(&mut p.wqkv, &[&t.wq, &t.wk, &t.wv], 0)?;
            // The raw component views are unused by the fused product.
            p.wq.offset = p.wqkv.offset;
            p.wk.offset = p.wq.offset + p.wq.bytes;
            p.wv.offset = p.wk.offset + p.wk.bytes;
            if !logical {
                p.wq = p.wqkv;
                p.wk = p.wqkv;
                p.wv = p.wqkv;
            }
            l.matrix(&mut p.wo_gate, &[&t.wo_gate], 0)?;
            l.matrix(&mut p.wo, &[&t.wo], 0)?;
            l.matrix(&mut p.w_decay_pad, &[&t.w_decay], 0)?;
            l.matrix(&mut p.w_beta_pad, &[&t.w_beta], 0)?;
            l.raw(&mut [&mut p.conv_w, &mut p.a_log, &mut p.dt_bias, &mut p.o_norm])?;
            p.total_bytes = l.size();
            MixerWeightsPlan::Gdp(p)
        }
        MixerSpec::SparseMqa(t) => {
            let mut p = SparseMqaWeightsPlan::from_trunk_block(spec, b)?;
            for s in [
                &mut p.mixer_read_logit,
                &mut p.mixer_write_logit,
                &mut p.mixer_retention_logit,
            ]
            .into_iter()
            .flatten()
            {
                l.raw(&mut [s])?;
            }
            l.raw(&mut [&mut p.mixer_norm_w])?;
            for (s, a) in [
                (&mut p.wq, &t.wq),
                (&mut p.wk, &t.wk),
                (&mut p.wv, &t.wv),
                (&mut p.wo, &t.wo),
            ] {
                l.matrix(s, &[a], 1)?;
            }
            if let Some(idx) = &mut p.indexer {
                let src = t.indexer.as_ref().ok_or("missing trunk indexer")?;
                let mut inner = layout(spec, l.base + l.cur.total_bytes(), logical, policy.speed, l.entries);
                inner.raw(&mut [&mut idx.q_input_norm_w, &mut idx.q_input_norm_b])?;
                inner.matrix(&mut idx.wq_b, &[&src.wq_b], 1)?;
                inner.matrix(&mut idx.wk, &[&src.wk], 1)?;
                inner.raw(&mut [&mut idx.weights_proj_pad, &mut idx.k_norm_w, &mut idx.k_norm_b])?;
                idx.total_bytes = inner.size();
                let slice = p.indexer_slice.as_mut().ok_or("missing indexer slice")?;
                place(&mut l.cur, slice, inner.cur.total_bytes())?;
                slice.bytes = idx.total_bytes;
                l.end = l.end.max(slice.offset + slice.bytes);
            }
            p.total_bytes = l.size();
            MixerWeightsPlan::SparseMqa(p)
        }
    };
    let mixer_slice = SpanSlice {
        offset: cur.alloc(l.cur.total_bytes())?.0,
        bytes: l.size(),
    };
    let mut l = layout(spec, cur.total_bytes(), logical, policy.speed, entries);
    let bit = 1u128.checked_shl(b.block_idx as u32).ok_or("too many trunk blocks")?;
    let ffn = match &b.ffn {
        Some(FfnSpec::Dense(t)) => {
            let mut p = DenseFfnWeightsPlan::from_block(spec, b)?;
            l.raw(&mut [
                &mut p.ffn_read_logit,
                &mut p.ffn_norm_w,
                &mut p.ffn_write_logit,
                &mut p.ffn_retention_logit,
            ])?;
            if policy.ffn[0] & bit != 0 {
                l.raw(&mut [&mut p.w1])?;
            } else {
                l.matrix(&mut p.w1, &[&t.w1], 2)?;
            }
            if policy.ffn[1] & bit != 0 {
                l.raw(&mut [&mut p.w2])?;
            } else {
                l.matrix(&mut p.w2, &[&t.w2], 2)?;
            }
            p.total_bytes = l.size();
            FfnWeightsPlan::Dense(p)
        }
        Some(FfnSpec::ShortcutMoe(t)) => {
            let mut p = MoeWeightsPlan::from_block(spec, b)?;
            l.raw(&mut [
                &mut p.shortcut_read_logit,
                &mut p.shortcut_norm_w,
                &mut p.ffn_read_logit,
                &mut p.ffn_norm_w,
                &mut p.ffn_write_logit,
                &mut p.ffn_retention_logit,
                &mut p.gate_w,
                &mut p.router_biases,
            ])?;
            l.matrix(&mut p.down_proj_w, &[&t.routed_expert_down_proj], 4)?;
            l.raw(&mut [&mut p.latent_norm_w])?;
            l.matrix(&mut p.up_proj_w, &[&t.routed_expert_up_proj], 4)?;
            if policy.ffn[0] & bit != 0 {
                l.raw(&mut [&mut p.shared_w1])?;
            } else {
                l.matrix(&mut p.shared_w1, &[&t.shared_w1], 3)?;
            }
            if policy.ffn[1] & bit != 0 {
                l.raw(&mut [&mut p.shared_w2])?;
            } else {
                l.matrix(&mut p.shared_w2, &[&t.shared_w2], 3)?;
            }
            l.raw(&mut [&mut p.w1_codes, &mut p.w1_scales, &mut p.w2_codes, &mut p.w2_scales])?;
            p.total_bytes = l.size();
            FfnWeightsPlan::ShortcutMoe(p)
        }
        None => FfnWeightsPlan::None,
    };
    let ffn_slice = if l.size() > 0 {
        Some(SpanSlice {
            offset: cur.alloc(l.cur.total_bytes())?.0,
            bytes: l.size(),
        })
    } else {
        None
    };
    Ok(StageBlockPlan {
        block_idx: b.block_idx,
        mixer_slice,
        mixer,
        ffn_slice,
        ffn,
    })
}

pub(in crate::engine::nemochonk::cards) fn logical(
    spec: &NemoChonkSpec,
    a: &StageArenaPlan,
) -> Result<StageArenaPlan, String> {
    let mut out = a.clone();
    let mut cur = LayoutCursor::new();
    let mut entries = vec![];
    cur.alloc(a.blocks.first().ok_or("empty trunk")?.mixer_slice.offset)?;
    for b in &mut out.blocks {
        *b = block(
            spec,
            &spec.blocks[b.block_idx],
            a.formats.raw_ffn,
            &mut cur,
            &mut entries,
            true,
        )?;
    }
    if entries != a.trunk || a.packed.is_none() {
        return Err("unbound or changed LBF16 trunk manifest".into());
    }
    Ok(out)
}

pub(in crate::engine::nemochonk::cards) fn workspace(spec: &NemoChonkSpec) -> Result<u64, String> {
    let largest = spec
        .gdp
        .conv_dim()
        .map_err(|e| e.to_string())?
        .max(spec.dim)
        .max(spec.n_heads.checked_mul(spec.head_dim).ok_or("trunk query size")?)
        .max(spec.moe.shared_hidden_dim().map_err(|e| e.to_string())?);
    let mut max = largest;
    for b in &spec.blocks {
        if let Some(FfnSpec::Dense(d)) = &b.ffn {
            max = max.max(dimensions(&d.w1.weight)?.0.into());
        }
    }
    let mut bytes = max.checked_mul(2048).ok_or("trunk workspace overflow")?;
    // TODO(rusty-bends-overhaul): disjoint row joins for every multi-tile matrix in a prompt block, through the maximum admitted tile.
    for b in &spec.blocks {
        let mut entries = vec![];
        block(
            spec,
            b,
            Default::default(),
            &mut LayoutCursor::new(),
            &mut entries,
            false,
        )?;
        let mut widths = [0u64; 2];
        for e in entries {
            let (n, k) = dimensions(&e.tensor)?;
            if tile_width(n, k, false)? < n {
                let sum = &mut widths[usize::from(e.part >= 2)];
                *sum = sum.checked_add(u64::from(n)).ok_or("trunk join width")?;
            }
        }
        for w in widths {
            bytes = bytes.max(w.checked_mul(2 * 4096).ok_or("trunk join bytes")?);
        }
    }
    Ok(bytes)
}

// The first pass builds the source list with provisional sizes. Once published,
// every subsequent pass must find each matrix, including fused and padded ones.
pub(super) fn size(spec: &NemoChonkSpec, t: &TensorSpec) -> Result<Option<(u64, u64)>, String> {
    let Some(index) = spec.lossless_sizes.get() else {
        return Ok(None);
    };
    let m = index.as_ref().map_err(Clone::clone)?;
    m.get(&t.name)
        .copied()
        .map(Some)
        .ok_or_else(|| format!("unindexed LBF16 matrix {}", t.name))
}

// TODO(rusty-bends-overhaul): each aligned table has one slot even when empty. Only real pairs contribute to traffic.
pub(super) fn measure(t: &TensorSpec, data: &[u8], head: bool) -> Result<(u64, u64), String> {
    let (n, k) = dimensions(t)?;
    let tile = tile_width(n, k, head)? as usize * k as usize * 2;
    if data.len() as u64 != t.bytes().map_err(|e| e.to_string())? {
        return Err(format!("invalid length for {}", t.name));
    }
    let (mut reserved, mut read) = (0u64, 0u64);
    for (j, chunk) in data.chunks(tile).enumerate() {
        let p = tile_excess(&t.name, j, &[chunk], 0)?.unwrap_or(0);
        let base = chunk.len() as u64 / 4 * 3 + 256;
        reserved = reserved
            .checked_add(base + (8 * p.max(1)).next_multiple_of(128))
            .ok_or("LBF16 size")?;
        read = read.checked_add(base + 8 * p).ok_or("LBF16 traffic")?;
    }
    Ok((reserved, read))
}

fn scan(spec: &NemoChonkSpec, dir: &Path) -> Result<BTreeMap<String, (u64, u64)>, String> {
    let store = SafetensorsStore::open(dir).map_err(|e| e.to_string())?;
    let mut entries = Vec::new();
    for b in &spec.blocks {
        block(spec, b, Default::default(), &mut LayoutCursor::new(), &mut entries, false)?;
    }
    prepare::matrices(
        &entries, 1,
        |e| e.tensor.bytes().map_err(|e| e.to_string()),
        |e| {
            let data = source(&store, e)?;
            Ok((e.tensor.name.clone(), measure(&e.tensor, &data, false)?))
        },
    )
}

// TODO(rusty-bends-overhaul): retain expanding FFNs and charge the optional speed policy against the same audited bytes.
pub(in crate::engine::nemochonk::cards) fn raw_ffn(spec: &NemoChonkSpec, speed: bool) -> Result<policy::Selection, String> {
    let mut raw = [0u128; 2];
    if let Some(dir) = &spec.checkpoint_dir {
        spec.lossless_sizes
            .get_or_init(|| scan(spec, dir))
            .as_ref()
            .map_err(Clone::clone)?;
    }
    if speed && spec.lossless_sizes.get().is_none() {
        return Err("LBF16 speed needs an audited checkpoint".into());
    }
    for b in &spec.blocks {
        let pair = match &b.ffn {
            Some(FfnSpec::Dense(d)) => [&d.w1, &d.w2],
            Some(FfnSpec::ShortcutMoe(m)) => [&m.shared_w1, &m.shared_w2],
            None => continue,
        };
        for (i, s) in pair.into_iter().enumerate() {
            let t = &s.weight;
            if let Some((bytes, traffic)) = size(spec, t)? {
                let (n, k) = dimensions(t)?;
                if bytes >= t.bytes().map_err(|e| e.to_string())?
                    || (speed && !policy::profitable(n, k, bytes, traffic)?) {
                    raw[i] |= 1u128.checked_shl(b.block_idx as u32).ok_or("too many trunk blocks")?;
                }
            }
        }
    }
    Ok(policy::Selection { ffn: raw, speed })
}

// TODO(rusty-bends-overhaul): replace each slab once by its active reads, retaining the uncompressed router and index scores.
pub(in crate::engine::nemochonk::cards) fn reads(
    spec: &NemoChonkSpec,
    b: &BlockSpec,
    f: &StageFormats,
) -> Result<u64, String> {
    let mut entries = vec![];
    let plan = block(spec, b, f.raw_ffn, &mut LayoutCursor::new(), &mut entries, false)?;
    let mut reads = StepReads::blocks(&[plan]).fixed();
    for e in entries {
        let active = if f.lbf16_trunk && !e.raw {
            size(spec, &e.tensor)?.map_or(e.dst.bytes, |v| v.1)
        } else {
            e.tensor.bytes().map_err(|e| e.to_string())?
        };
        reads = reads
            .checked_sub(e.dst.bytes)
            .and_then(|x| x.checked_add(active))
            .ok_or("block traffic")?;
    }
    Ok(reads)
}

// One target readout plus one complete draft pass, including the shared readout a second time.
pub(in crate::engine::nemochonk::cards) fn boundary_reads(
    spec: &NemoChonkSpec,
    f: &StageFormats,
) -> Result<(u64, u64), String> {
    let p = mtp_plan(spec, f)?;
    let mut draft = 0u64;
    for (_, l) in &p.layers {
        draft += l.moe.gate_w.bytes + l.attn.indexer.as_ref().ok_or("draft index")?.weights_proj_pad.bytes;
    }
    let mut all = *f;
    all.lbf16_head = true;
    all.lbf16_drafter = true;
    let store = spec
        .checkpoint_dir
        .as_ref()
        .filter(|_| f.lbf16_head)
        .map(|dir| SafetensorsStore::open(dir).map_err(|e| e.to_string()))
        .transpose()?;
    let mut head = 0;
    for (i, t) in head_and_drafter(&all, spec)?.into_iter().enumerate() {
        let read = if let Some(store) = &store {
            check_source(store, t)?;
            measure(
                t,
                store
                    .tensor_bytes(&t.name)
                    .map_err(|e| e.to_string())?
                    .ok_or("missing draft")?,
                i == 0,
            )?
            .1
        } else if f.lbf16_head {
            let (n, k) = dimensions(t)?;
            matrix_slab(n, k, i == 0)?
        } else {
            t.bytes().map_err(|e| e.to_string())?
        };
        if i == 0 {
            head = read
        }
        draft = draft.checked_add(read).ok_or("draft traffic")?;
    }
    Ok((head, draft))
}

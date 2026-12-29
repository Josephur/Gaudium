//! The safetensors index: which tensors a checkpoint has, which of them have scales, and whether they are the expected ones.

use super::{cadd, cmul, NemoChonkSpec, SpecError};
use super::config::{DsaSharing, ModuleScalePresence, MtpConfig, QuantizationConfig};
use super::params::{RawBlock, RawFfn, RawMixer};
use crate::json::{parse_json, JsonValue};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct IndexInfo {
    pub weight_map: BTreeMap<String, String>,
    pub shards: Vec<String>,
    pub total_size: Option<u64>,
}

pub(super) fn parse_index_json(text: &str) -> Result<IndexInfo, SpecError> {
    let root = parse_json(text).map_err(|e| SpecError(format!("safetensors index: {e}")))?;
    let obj = root
        .as_object()
        .ok_or_else(|| SpecError("safetensors index root must be a JSON object".into()))?;
    for (k, _) in obj {
        if k != "metadata" && k != "weight_map" {
            return Err(SpecError(format!(
                "safetensors index contains unknown top-level key {k:?}"
            )));
        }
    }
    let total_size = match root.get("metadata") {
        None | Some(JsonValue::Null) => None,
        Some(meta) => {
            if !meta.as_object().is_some() {
                return Err(SpecError(
                    "safetensors index metadata must be an object".into(),
                ));
            }
            match meta.get("total_size") {
                None | Some(JsonValue::Null) => None,
                Some(v) => Some(v.as_u64().ok_or_else(|| {
                    SpecError("safetensors index metadata.total_size must be a u64".into())
                })?),
            }
        }
    };
    let wm_entries = root
        .get("weight_map")
        .and_then(JsonValue::as_object)
        .ok_or_else(|| SpecError("safetensors index missing weight_map object".into()))?;

    let mut weight_map = BTreeMap::new();
    let mut shard_set = BTreeSet::new();
    let mut shards = Vec::new();
    for (tensor_name, shard_val) in wm_entries {
        let shard = shard_val.as_str().ok_or_else(|| {
            SpecError(format!(
                "safetensors index weight_map[{tensor_name:?}] must be a string"
            ))
        })?;
        if weight_map
            .insert(tensor_name.clone(), shard.to_owned())
            .is_some()
        {
            return Err(SpecError(format!(
                "safetensors index contains duplicate weight_map entry {tensor_name:?}"
            )));
        }
        if shard_set.insert(shard.to_owned()) {
            shards.push(shard.to_owned());
        }
    }
    Ok(IndexInfo {
        weight_map,
        shards,
        total_size,
    })
}

/// Checks all-or-none `.qscale_weight` presence across `prefixes` in `weight_map`.
fn check_family_scales(
    prefixes: &[String],
    weight_map: &BTreeMap<String, String>,
    family_label: &str,
) -> Result<bool, SpecError> {
    if prefixes.is_empty() {
        return Ok(false);
    }
    let mut present = 0usize;
    let mut missing_sample: Option<&str> = None;
    for p in prefixes {
        let key = format!("{p}.qscale_weight");
        if weight_map.contains_key(&key) {
            present += 1;
        } else if missing_sample.is_none() {
            missing_sample = Some(p.as_str());
        }
    }
    if present == 0 {
        Ok(false)
    } else if present == prefixes.len() {
        Ok(true)
    } else {
        Err(SpecError(format!(
            "inconsistent FP8 qscale_weight tensors for {family_label}: found {present}/{} \
             (missing e.g. {}.qscale_weight)",
            prefixes.len(),
            missing_sample.unwrap_or("?")
        )))
    }
}

pub(super) fn discover_scale_presence(
    raw_blocks: &[RawBlock],
    mtp: Option<&MtpConfig>,
    quant: Option<&QuantizationConfig>,
    index: Option<&IndexInfo>,
) -> Result<ModuleScalePresence, SpecError> {
    let Some(idx) = index else {
        return Ok(ModuleScalePresence::default_for_quant(quant));
    };

    let any_qscale = idx
        .weight_map
        .keys()
        .any(|k| k.ends_with(".qscale_weight"));
    if quant.is_none() {
        if any_qscale {
            return Err(SpecError(
                "safetensors index contains .qscale_weight tensors, but params.json has no \
                 quantization block"
                    .into(),
            ));
        }
        return Ok(ModuleScalePresence::default());
    }

    let mut dense_ffn_p = Vec::new();
    let mut sparse_attn_p = Vec::new();
    let mut indexer_q_p = Vec::new();
    let mut shared_exp_p = Vec::new();
    let mut gdp_p = Vec::new();
    let mut latent_p = Vec::new();

    for b in raw_blocks {
        let m = b.mixer_sublayer_idx;
        match b.mixer {
            RawMixer::Gdp => {
                for leaf in ["wq", "wk", "wv", "wo_gate", "wo"] {
                    gdp_p.push(format!("layers.{m}.attention.{leaf}"));
                }
            }
            RawMixer::SparseMqa => {
                for leaf in ["wq", "wk", "wv", "wo"] {
                    sparse_attn_p.push(format!("layers.{m}.attention.{leaf}"));
                }
                if b.dsa_sharing == DsaSharing::Full {
                    indexer_q_p.push(format!("layers.{m}.attention.indexer.wq_b"));
                }
            }
        }
        match b.ffn {
            RawFfn::None => {}
            RawFfn::Dense => {
                let f = b.ffn_sublayer_idx.expect("dense ffn has sublayer idx");
                dense_ffn_p.push(format!("layers.{f}.ffn.ffn.w1"));
                dense_ffn_p.push(format!("layers.{f}.ffn.ffn.w2"));
            }
            RawFfn::ShortcutMoe => {
                shared_exp_p.push(format!("layers.{m}.shared_experts.w1"));
                shared_exp_p.push(format!("layers.{m}.shared_experts.w2"));
                latent_p.push(format!("layers.{m}.routed_expert_down_proj"));
                latent_p.push(format!("layers.{m}.routed_expert_up_proj"));
            }
        }
    }

    let mut mtp_attn_p = Vec::new();
    let mut mtp_indexer_q_p = Vec::new();
    let mut mtp_shared_p = Vec::new();
    let mut mtp_linear_p = Vec::new();
    if let Some(m) = mtp {
        mtp_linear_p.push("mtp_linear".to_owned());
        for li in 0..m.n_layers {
            for leaf in ["wq", "wk", "wv", "wo"] {
                mtp_attn_p.push(format!("mtp_layers.{li}.attention.{leaf}"));
            }
            mtp_indexer_q_p.push(format!("mtp_layers.{li}.attention.indexer.wq_b"));
            mtp_shared_p.push(format!("mtp_layers.{li}.shared_experts.w1"));
            mtp_shared_p.push(format!("mtp_layers.{li}.shared_experts.w2"));
            latent_p.push(format!("mtp_layers.{li}.routed_expert_down_proj"));
            latent_p.push(format!("mtp_layers.{li}.routed_expert_up_proj"));
        }
    }

    Ok(ModuleScalePresence {
        dense_ffn: check_family_scales(&dense_ffn_p, &idx.weight_map, "dense FFN")?,
        sparse_attn: check_family_scales(&sparse_attn_p, &idx.weight_map, "sparse attention")?,
        indexer_q: check_family_scales(&indexer_q_p, &idx.weight_map, "indexer wq_b")?,
        shared_experts: check_family_scales(&shared_exp_p, &idx.weight_map, "shared experts")?,
        gdp: check_family_scales(&gdp_p, &idx.weight_map, "GDP projections")?,
        latent_moe_proj: check_family_scales(&latent_p, &idx.weight_map, "latent MoE down/up")?,
        mtp_attn: check_family_scales(&mtp_attn_p, &idx.weight_map, "MTP attention")?,
        mtp_indexer_q: check_family_scales(&mtp_indexer_q_p, &idx.weight_map, "MTP indexer wq_b")?,
        mtp_shared_experts: check_family_scales(&mtp_shared_p, &idx.weight_map, "MTP shared experts")?,
        mtp_linear: check_family_scales(&mtp_linear_p, &idx.weight_map, "MTP linear")?,
    })
}

pub(super) fn count_and_validate_index(
    spec: &NemoChonkSpec,
    index: Option<&IndexInfo>,
) -> Result<usize, SpecError> {
    let computed_bytes = spec.total_weight_bytes()?;

    // A params.json may claim many layers of many experts, so they are never all listed at once.
    // TODO(rusty-bends-overhaul): a list is no longer than one block with its experts, and the
    // names that are kept are names of the index.
    let mut count = 0u64;
    let mut expected_names = BTreeSet::new();
    for (tensors, experts) in spec.tensor_groups() {
        count = cadd(count, tensors.len() as u64, "tensor count")?;
        if let Some(e) = experts {
            count = cadd(count, cmul(e.num_experts, 4, "expert tensor count")?, "tensor count")?;
        }
        let Some(idx) = index else { continue };
        for t in tensors.into_iter().chain(experts.into_iter().flat_map(|e| e.tensor_specs(None))) {
            if !idx.weight_map.contains_key(&t.name) {
                return Err(SpecError(format!(
                    "safetensors index missing expected tensor {:?}",
                    t.name
                )));
            }
            if let Some(twice) = expected_names.replace(t.name) {
                return Err(SpecError(format!(
                    "internal spec error: duplicate tensor name {twice:?}"
                )));
            }
        }
    }
    let count = usize::try_from(count).map_err(|_| SpecError("tensor count overflows usize".into()))?;
    let Some(idx) = index else {
        return Ok(count);
    };

    for actual_name in idx.weight_map.keys() {
        if !expected_names.contains(actual_name.as_str()) {
            return Err(SpecError(format!(
                "safetensors index contains unexpected or unsupported tensor {actual_name:?}"
            )));
        }
    }

    if let Some(meta_bytes) = idx.total_size {
        if meta_bytes != computed_bytes {
            return Err(SpecError(format!(
                "safetensors index metadata.total_size ({meta_bytes} B) does not match spec \
                 computed bytes ({computed_bytes} B)"
            )));
        }
    }

    Ok(count)
}

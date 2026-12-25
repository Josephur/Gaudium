//! Shared pre-card host and cgroup memory admission for all Direct-SCAL families.
//!
//! Every Direct family builds its ordered load [`Stage`]s from its own geometry, precision, cache
//! state, drafter, and vision encoder, then passes them with any per-request/lane stages (such as
//! `LaneImages::stage`) to [`check`] before opening the card or loading a host-CPU vision encoder.
//!
//! Pages of mapped files (safetensors checkpoints, warm `--fp8-cache` mappings) are not charged as
//! anonymous host scratch: the kernel reclaims them under pressure.
use super::packing::in_memory;
use super::AHEAD;
use crate::engine::direct_vit::qwen_vl::Site;
use crate::hostmem::{check_load, Stage};
use crate::model_spec::ModelSpec;
use crate::vision::host_vit::{HostVision, LayerNormWeights, PackedLinear};
use crate::vision::VisionSpec;
use std::path::Path;

/// Refuses a Direct load whose `steps` plus optional per-request/lane stages (`requests`) exceed
/// the host or cgroup memory currently available to this process, before opening the card.
// TODO(rusty-bends-overhaul): every load stage and per-request stage is weighed together by
// `hostmem::check_load` before opening `/dev/accel/accel0`.
pub(crate) fn check(
    steps: &[Stage],
    requests: impl IntoIterator<Item = Stage>,
) -> Result<(), String> {
    let mut extra = requests.into_iter();
    if let Some(first) = extra.next() {
        let mut all = Vec::with_capacity(steps.len() + 1);
        all.extend_from_slice(steps);
        all.push(first);
        all.extend(extra);
        check_load(&all)
    } else {
        check_load(steps)
    }
}

/// One weight-packing/sending [`Stage`] backed by [`super::packing::in_memory`], adding `beside`
/// bytes that remain live throughout the pool (such as prebuilt RoPE tables or scale maps).
// TODO(rusty-bends-overhaul): `scratch` never falls below `in_memory(made, threads) + beside`
// (saturating) and keeps zero bytes after upload completes.
pub(crate) fn packing_stage(
    what: &'static str,
    made: impl IntoIterator<Item = [u64; 2]>,
    beside: u64,
    threads: usize,
) -> Stage {
    Stage {
        what,
        keeps: 0,
        scratch: in_memory(made, threads).saturating_add(beside),
    }
}

/// Peak host scratch of streaming items in order through [`super::in_order`], where at most
/// [`AHEAD`] items exist concurrently.
// TODO(rusty-bends-overhaul): every contiguous window of up to `AHEAD` items fits within the
// returned byte peak.
pub(crate) fn in_order_peak(costs: impl IntoIterator<Item = u64>) -> u64 {
    let costs: Vec<u64> = costs.into_iter().collect();
    let window = AHEAD.min(costs.len());
    if window == 0 {
        return 0;
    }
    let mut sum: u64 = costs[..window]
        .iter()
        .copied()
        .fold(0, u64::saturating_add);
    let mut peak = sum;
    for i in window..costs.len() {
        sum = sum
            .saturating_sub(costs[i - window])
            .saturating_add(costs[i]);
        peak = peak.max(sum);
    }
    peak
}

/// Cache entry stem used by `ExtPacker::fp8_matrix_as` for dense FP8 matrix `name` of `spec`:
/// routed MoE shared-only MLPs append `_shared` and FP8-KV V projections append `_kv8`.
// TODO(rusty-bends-overhaul): matches `ExtPacker::fp8_matrix_as` cache entry naming for routed
// MoE shared MLPs and FP8-KV V projections.
pub(crate) fn fp8_entry_name(spec: &ModelSpec, name: &str) -> String {
    let shared_only = spec.moe_routed
        && ["_W_gate", "_W_up", "_W_down"]
            .iter()
            .any(|s| name.ends_with(s));
    let kv8_rows = crate::verified::kv_is_fp8(crate::engine::qwen3::kv8::trunk_dtype(spec))
        && name.ends_with("_W_v");
    if shared_only {
        format!("{name}_shared")
    } else if kv8_rows {
        format!("{name}_kv8")
    } else {
        name.to_owned()
    }
}

/// Whether `dir` holds a valid warm FP8 cache entry (`entry.w8` + `entry.scale`) of shape
/// `[rows, cols]` that `ExtPacker` maps without allocating host conversion buffers.
// TODO(rusty-bends-overhaul): returns true only when `.w8` and `.scale` exist in `dir` with
// exact `[rows, cols]` dimensions and valid positive finite scales.
pub(crate) fn fp8_cached(dir: Option<&Path>, entry: &str, rows: u64, cols: u64) -> bool {
    let (Ok(n), Ok(k)) = (usize::try_from(rows), usize::try_from(cols)) else {
        return false;
    };
    dir.is_some_and(|d| matches!(crate::fp8::cache_scales(d, entry, n, k), Ok(Some(_))))
}

/// Host-memory [`Stage`] for a Qwen-VL vision encoder (`Qwen3`, `Qwen3.8`, `Qwen3.6`, `Qwen4`),
/// covering both [`Site::Host`] (`HostVision::stage`) and [`Site::Card`] (`QwenVision::load`
/// keeping `HostFront`, merger biases, and DeepStack norms while staging one layer and the
/// merger adapter transiently).
// TODO(rusty-bends-overhaul): `keeps` covers every buffer retained on the host by `HostVision` or
// `QwenVision`, and `scratch` covers the peak transient host buffers alive during loading.
pub(crate) fn qwen_vl_vision_stage(vs: &VisionSpec, site: &Site) -> Stage {
    match site {
        Site::Host(_) => HostVision::stage(vs),
        Site::Card(tower) => {
            let (h, inter, mw, out) = (vs.hidden, vs.intermediate, vs.merged_width(), vs.out_hidden);
            let deep = vs.deepstack.len() as u64;
            let front = PackedLinear::bytes_of(h, vs.patch_row())
                .saturating_add(vs.n_pos.saturating_mul(h).saturating_mul(2));
            let biases = deep.saturating_add(1).saturating_mul(out).saturating_mul(4);
            let norms = deep.saturating_mul(LayerNormWeights::bytes_of(mw));
            let keeps = front.saturating_add(biases).saturating_add(norms);

            // `QwenVision::load` holds the main merger adapter across `DirectVit::load`'s layer loop.
            let adapter = mw
                .saturating_mul(mw)
                .saturating_add(out.saturating_mul(mw))
                .saturating_mul(2)
                .saturating_add(mw.saturating_add(out).saturating_mul(4));
            let layer = LayerNormWeights::bytes_of(h)
                .saturating_mul(2)
                .saturating_add(
                    h.saturating_mul(h)
                        .saturating_mul(4)
                        .saturating_add(h.saturating_mul(inter).saturating_mul(2))
                        .saturating_mul(2),
                )
                .saturating_add(h.saturating_mul(5).saturating_add(inter).saturating_mul(4));
            let layer_pad = h
                .saturating_mul(
                    u64::from(tower.heads)
                        .saturating_mul(128)
                        .max(u64::from(tower.mlp).next_multiple_of(256)),
                )
                .saturating_mul(2);
            let mw_pad = mw.next_multiple_of(128);
            let out_pad = out.next_multiple_of(128);
            let adapter_pad = mw_pad.saturating_mul(mw_pad.max(out_pad)).saturating_mul(2);
            let turn_table = u64::from(tower.slots).saturating_mul(128 * 4);
            let input_zero = u64::from(tower.width)
                .saturating_mul(u64::from(tower.slots))
                .saturating_mul(4);
            let merged_zero = tower
                .adapter
                .first()
                .map_or(0, |&k| u64::from(k).saturating_mul(u64::from(tower.tokens())).saturating_mul(2));
            let patch_raw = h.saturating_mul(vs.patch_row()).saturating_mul(2);
            let transient = layer
                .saturating_add(layer_pad)
                .max(adapter_pad)
                .max(turn_table)
                .max(input_zero)
                .max(merged_zero);
            let scratch = adapter.saturating_add(transient).max(patch_raw);

            Stage {
                what: "uploading the vision tower",
                keeps,
                scratch,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_load::packing::sending;
    use crate::engine::direct_vit::qwen_vl;
    use crate::hostmem::{peak, Group, HostMemory};
    use crate::verified::KvDtype;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn test_spec(moe_routed: bool, kv_dtype: KvDtype) -> ModelSpec {
        let mut s = ModelSpec::from_config_json(
            r#"{
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "model_type": "qwen3_5_moe",
                "text_config": {
                    "model_type": "qwen3_5_moe_text",
                    "hidden_size": 2048, "intermediate_size": 512, "vocab_size": 248320,
                    "num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2,
                    "head_dim": 256, "full_attention_interval": 4,
                    "linear_num_key_heads": 16, "linear_num_value_heads": 32, "linear_conv_kernel_dim": 4,
                    "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512
                }
            }"#,
        )
        .unwrap();
        s.moe_routed = moe_routed;
        s.kv_dtype = kv_dtype;
        s
    }

    #[test]
    fn check_weighs_load_and_request_stages_against_host_and_cgroup_bounds() {
        let load = [
            Stage { what: "weights", keeps: 0, scratch: 3 * GIB },
            Stage { what: "vision", keeps: 512 * MIB, scratch: 128 * MIB },
        ];
        let shelf = Stage { what: "lane shelf", keeps: 4 * GIB, scratch: 0 };

        // Combine load + request stages just as `check` does.
        let mut all = load.to_vec();
        all.push(shelf);
        let (need, who) = peak(&all);
        assert_eq!((need, who), (512 * MIB + 4 * GIB, "lane shelf"));

        // Plain host boundary.
        assert_eq!(HostMemory::of_host(need).admit_load(&all), Ok(()));
        let err = HostMemory::of_host(need - 1).admit_load(&all).unwrap_err();
        assert!(err.contains("lane shelf"), "{err}");
        assert!(err.contains("Its steps:"), "{err}");

        // Tight cgroup limit refuses even with abundant host RAM.
        let used = 2 * GIB;
        let cg_ok = HostMemory {
            host_available: 256 * GIB,
            groups: vec![Group { limit: Some(used + need), high: None, in_use: Some(used) }],
            unread: None,
        };
        assert_eq!(cg_ok.admit_load(&all), Ok(()));
        let cg_tight = HostMemory {
            host_available: 256 * GIB,
            groups: vec![Group { limit: Some(used + need - 1), high: None, in_use: Some(used) }],
            unread: None,
        };
        let cg_err = cg_tight.admit_load(&all).unwrap_err();
        assert!(cg_err.contains("control group limit") && cg_err.contains("lane shelf"), "{cg_err}");

        // Live `check` admits a zero-byte stage list and refuses an impossible u64::MAX stage.
        assert_eq!(check(&[], []), Ok(()));
        let huge = [Stage { what: "impossible", keeps: 0, scratch: u64::MAX / 2 }];
        let live_err = check(&huge, [shelf]).unwrap_err();
        assert!(live_err.contains("impossible") && live_err.contains("lane shelf"), "{live_err}");
    }

    #[test]
    fn fp8_entry_name_and_fp8_cached_validate_cache_files() {
        let dense_bf = test_spec(false, KvDtype::KvBf16);
        let moe_bf = test_spec(true, KvDtype::KvBf16);
        let dense_kv8 = test_spec(false, KvDtype::KvFp8);

        assert_eq!(fp8_entry_name(&dense_bf, "L0_W_gate"), "L0_W_gate");
        assert_eq!(fp8_entry_name(&moe_bf, "L0_W_gate"), "L0_W_gate_shared");
        assert_eq!(fp8_entry_name(&moe_bf, "L0_W_up"), "L0_W_up_shared");
        assert_eq!(fp8_entry_name(&moe_bf, "L0_W_down"), "L0_W_down_shared");
        assert_eq!(fp8_entry_name(&moe_bf, "L0_W_k"), "L0_W_k");
        assert_eq!(fp8_entry_name(&dense_bf, "L0_W_v"), "L0_W_v");
        assert_eq!(fp8_entry_name(&dense_kv8, "L0_W_v"), "L0_W_v_kv8");

        let dir = std::env::temp_dir().join(format!("gaudium-direct-host-fp8-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        assert!(!fp8_cached(None, "L0_W_up", 64, 32));
        assert!(!fp8_cached(Some(&dir), "L0_W_up", 64, 32));

        std::fs::File::create(dir.join("L0_W_up.w8")).unwrap().set_len(64 * 32).unwrap();
        assert!(!fp8_cached(Some(&dir), "L0_W_up", 64, 32), "missing .scale must miss");

        std::fs::write(dir.join("L0_W_up.scale"), 1.0f32.to_le_bytes().repeat(64)).unwrap();
        assert!(fp8_cached(Some(&dir), "L0_W_up", 64, 32));
        assert!(!fp8_cached(Some(&dir), "L0_W_up", 64, 64), "wrong cols must miss");
        assert!(!fp8_cached(Some(&dir), "L0_W_up", 32, 32), "wrong rows must miss");

        // Zero or NaN scale must miss.
        std::fs::write(dir.join("L0_W_up.scale"), 0.0f32.to_le_bytes().repeat(64)).unwrap();
        assert!(!fp8_cached(Some(&dir), "L0_W_up", 64, 32), "non-positive scale must miss");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn qwen_vl_vision_stage_covers_host_and_card_sites() {
        let vs = crate::vision::test_util::qwen38_vision_spec();
        let tower = qwen_vl::tower(&vs, 4096).unwrap();
        let host = qwen_vl_vision_stage(&vs, &Site::Host(0));
        let card = qwen_vl_vision_stage(&vs, &Site::Card(tower));

        assert_eq!(host, HostVision::stage(&vs));
        assert_eq!(card.what, "uploading the vision tower");
        assert!(card.keeps > 0 && card.scratch > 0);
        assert!(host.keeps > card.keeps, "host vision ({host:?}) keeps more than card ({card:?})");
    }

    #[test]
    fn packing_stage_and_in_order_peak_match_concurrent_bounds() {
        let made = [[64 * MIB, 8 * MIB], [128 * MIB, 16 * MIB]];
        let st = packing_stage("weights", made, 32 * MIB, 4);
        assert_eq!(st.what, "weights");
        assert_eq!(st.keeps, 0);
        assert_eq!(st.scratch, in_memory(made, 4) + 32 * MIB);
        assert!(st.scratch > sending(4) + 32 * MIB);

        assert_eq!(in_order_peak([]), 0);
        assert_eq!(in_order_peak([10, 20, 30]), 60);
        let seq = [1, 2, 3, 4, 5, 6, 7, 8, 100, 1];
        assert_eq!(in_order_peak(seq), 2 + 3 + 4 + 5 + 6 + 7 + 8 + 100);
    }
}

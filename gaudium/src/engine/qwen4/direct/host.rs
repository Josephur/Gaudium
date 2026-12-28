//! Host-memory accounting for Direct Qwen4 loads before the card is opened.
//!
//! Every Direct Qwen4 load path (single-lane block verifier, multi-lane server, standalone batch
//! via `Setup::check_host`, and the one-row BF16 diagnostic path) builds its ordered [`Stage`]
//! list from the model's actual geometry and passes it to [`crate::engine::direct_load::host::check`]
//! before opening the card (and before loading a host-CPU vision tower).
//!
//! Pages of mapped files (safetensors shards, warm `--fp8-cache` `.w8` mappings) are not counted
//! as anonymous scratch: the kernel reclaims them under pressure. Adaptive background PLE RAM
//! (`qwen4_ple_ram`, `hostmem::share`) is likewise not charged here because it runs after load
//! completion, reserves `hostmem::ROOM`, and degrades to partial RAM or NVMe when memory is tight;
//! explicit `--ple-tier ram` requests are validated separately by `plan_direct_ple_dir`.
use super::draft::DraftPlan;
use super::planner::{copied, DecodePlan, RowsPlan, ROPE_ROW};
use super::weights::packed;
use crate::engine::direct_load::host::{
    check, fp8_cached, fp8_entry_name, in_order_peak, packing_stage, qwen_vl_vision_stage,
};
use crate::engine::direct_vit::qwen_vl::Site;
use crate::engine::fp8_graph::FP8_MATRIX_SUFFIXES;
use crate::engine::shared::drafts::dflash2::DV_HEAD;
use crate::engine::qwen4::{split_layer, KV_CHUNK};
use crate::hostmem::Stage;
use crate::model_spec::ModelSpec;
use crate::vision::VisionSpec;
use std::collections::BTreeMap;
use std::path::Path;

/// Description of one Direct Qwen4 load for pre-card host-memory admission.
pub(super) struct HostLoad<'a> {
    pub spec: &'a ModelSpec,
    /// Target model plan (weights layout and context length).
    pub plan: &'a RowsPlan,
    /// Optional FP8 cache directory (`--fp8-cache`).
    pub fp8_cache: Option<&'a Path>,
    /// Single-lane or multi-lane DFlash2 drafter plan, if any.
    pub draft: Option<&'a DraftPlan>,
    /// Vision tower spec and placement (`Card` or `Host`), if vision is enabled.
    pub vision: Option<(&'a VisionSpec, &'a Site)>,
    /// Per-lane kept image shelf (`LaneImages::stage`) on multi-lane loads with vision.
    pub lane_media: Option<Stage>,
    /// Weight-packing threads (`direct_load::packing::load_threads`).
    pub threads: usize,
}

/// Host memory `[kept_until_uploaded, transient_while_making]` allocated by `Qwen4Packer` /
/// `WeightPacker` / `ExtPacker` for weight `name` of `bytes` device bytes.
///
/// Mapped-verbatim tensors (`embed_table`, `W_lm`, BF16-checkpoint `EW12`/`EW3`, cached FP8
/// matrices, unpermuted BF16 weights) return `[0, 0]`. `rope_c` / `rope_s` are accounted for
/// separately because `build_rope_tables` builds and retains both tables across the whole pool.
// TODO(rusty-bends-overhaul): every owned heap buffer produced by Qwen4Packer/ExtPacker for a
// weight is counted with its exact byte extent, and mapped files contribute zero anonymous scratch.
fn weight_host_alloc(
    spec: &ModelSpec,
    cache: Option<&Path>,
    name: &str,
    bytes: u64,
    matrix: Option<packed::Matrix>,
) -> [u64; 2] {
    let base = copied(name).unwrap_or(name).trim_end_matches("#t");
    match base {
        // Built once before the upload pool and kept beside it; counted separately.
        "rope_c" | "rope_s" => return [0, 0],
        // Always mapped verbatim from safetensors (`vocabulary(...)`).
        "embed_table" | "W_lm" => return [0, 0],
        // Borrowed directly from safetensors.
        "F_hc_norm_w" | "F_hc_W_up" => return [0, 0],
        // Scaled in memory (`bf16_div_streams`) or generated tables/constants.
        "F_hc_W_dn" | "sp_parent" | "sp_depth" | "q4_quarter" | "zero_slot" => {
            return [bytes, 0];
        }
        _ if base.starts_with("#cast.") || base.starts_with("#table.") => {
            return [bytes, 0];
        }
        _ => {}
    }

    if let Some(m) = matrix {
        let rows = (m.count as u64).saturating_mul(m.n as u64);
        let cols = m.k as u64;
        if m.code == 1 {
            // FP8 matrix via ExtPacker::fp8_matrix: warm cache maps `.w8` (0 heap);
            // cold conversion allocates `w8` (`bytes`) + `scale` (`rows * 4`).
            let entry = fp8_entry_name(spec, base);
            if fp8_cached(cache, &entry, rows, cols) {
                return [0, 0];
            }
            return [bytes, rows.saturating_mul(4)];
        }
        // BF16 matrix (`m.code == 2`)
        if let Some((_, suffix)) = split_layer(base) {
            if matches!(suffix, "EW12" | "EW3") {
                // BF16 checkpoint maps the fused 3-D expert bank verbatim; native FP8 checkpoint
                // dequantises every expert to BF16 in host RAM.
                return if spec.fp8_quantized {
                    [bytes, rows.saturating_mul(4)]
                } else {
                    [0, 0]
                };
            }
            if spec.fp8_quantized && FP8_MATRIX_SUFFIXES.contains(&suffix) {
                return [bytes, rows.saturating_mul(4)];
            }
            if spec.is_moe() && matches!(suffix, "W_gate" | "W_up" | "W_down") {
                // ExtPacker routes MoE W_gate/W_up/W_down through `dequantise` (`wide_mlp`).
                return [bytes, rows.saturating_mul(4)];
            }
            return match suffix {
                "W_qkvz" | "W_v" | "W_ba" => [bytes, 0],
                "W_qg" if spec.attn_gate => [bytes, 0],
                "ahc_W_dn" | "mhc_W_dn" | "ahc_W_inj" | "mhc_W_inj" => [bytes, 0],
                _ => [0, 0],
            };
        }
    }

    if let Some((_, suffix)) = split_layer(base) {
        if suffix.ends_with("_scale")
            || suffix.ends_with("_cs")
            || suffix.ends_with("_sa")
            || suffix == "EW_int_sa"
        {
            return [bytes, 0];
        }
        return match suffix {
            // Borrowed directly from safetensors.
            "w_in" | "w_post" | "ahc_norm_w" | "mhc_norm_w" | "ple_nk_w" | "ple_nq_w"
            | "ple_nc_w" | "W_ple_k" | "W_ple_v" | "W_iqk" | "ahc_W_up" | "mhc_W_up"
            | "W_router" | "W_sgate" | "W_k" | "W_o" => [0, 0],
            // Scaled or permuted into owned host Vecs.
            "ple_conv_w" => [bytes, bytes],
            "ahc_W_dn" | "mhc_W_dn" | "ahc_W_inj" | "mhc_W_inj" | "W_qkvz" | "W_v" | "W_ba"
            | "conv_w" | "conv_b" | "A_log" | "dt_bias" | "norm_w" | "qn_w" | "kn_w"
            | "iqn_w" | "ikn_w" => [bytes, 0],
            "W_qg" if spec.attn_gate => [bytes, 0],
            "W_gate" | "W_up" | "W_down" if spec.is_moe() => [bytes, 0],
            "EW12" | "EW3" => {
                if spec.fp8_quantized {
                    [bytes, 0]
                } else {
                    [0, 0]
                }
            }
            _ => [bytes, 0],
        };
    }

    [bytes, 0]
}

/// Host memory peak of uploading `plan`'s target weights, FP8 conversions, RoPE tables, and
/// `direct_load::packing` transfer buffers (`packed::each_weight`).
// TODO(rusty-bends-overhaul): the returned scratch bounds the pre-pass scale extraction,
// RoPE table construction (`4 * rope_one`), and concurrent weight packing beside live `cos`/`sin`
// and derived scale tables.
fn target_weights_stage(
    spec: &ModelSpec,
    plan: &RowsPlan,
    fp8_cache: Option<&Path>,
    threads: usize,
) -> Result<Stage, String> {
    let matrices = packed::catalog(plan).map_err(|e| e.to_string())?;
    let rope_one = plan.max_ctx.saturating_mul(ROPE_ROW);

    // Derived FP8 scale pre-pass before `link.pool` (dense FP8 projections only).
    let mut scales_bytes = 0u64;
    let mut prepass_scratch = 0u64;
    if spec.fp8_weights {
        for (name, m) in &matrices {
            if m.code == 1 && m.count == 1 {
                let rows = m.n as u64;
                let cols = m.k as u64;
                let sc = rows.saturating_mul(4);
                scales_bytes = scales_bytes.saturating_add(sc);
                let entry = fp8_entry_name(spec, name);
                if !fp8_cached(fp8_cache, &entry, rows, cols) {
                    prepass_scratch =
                        prepass_scratch.max(rows.saturating_mul(cols).saturating_add(sc));
                }
            }
        }
    }

    // `link.pool` weight stream: every weight in the layout, with mapped files contributing 0.
    let made = plan.layout.weights_iter().map(|(name, bytes)| {
        let base = copied(name).unwrap_or(name);
        let m = matrices.get(name).or_else(|| matrices.get(base)).copied();
        weight_host_alloc(spec, fp8_cache, name, bytes, m)
    });
    let beside = scales_bytes.saturating_add(rope_one.saturating_mul(2));
    let mut stage = packing_stage(
        "converting and sending Qwen4 weights and RoPE tables",
        made,
        beside,
        threads,
    );

    // Phase 1: derived-scale pre-pass; Phase 2: `build_rope_tables` (`f32` + `u8` pairs);
    // Phase 3: `link.pool` while `cos`, `sin` (`2 * rope_one`) and `scales` remain live.
    let phase1 = scales_bytes.saturating_add(prepass_scratch);
    let phase2 = scales_bytes.saturating_add(rope_one.saturating_mul(4));
    stage.scratch = stage.scratch.max(phase1).max(phase2);
    Ok(stage)
}

/// Host memory peak of one DFlash2 drafter weight inside `Checkpoint::stream`.
fn draft_item_bytes(name: &str, bytes: u64, is_matrix: bool) -> u64 {
    if name == DV_HEAD {
        // `draft_vocab_rows` owned BF16 source + transposed packed matrix live together in `pack`.
        return bytes.saturating_mul(2);
    }
    if matches!(name, "rope128_c" | "rope128_s") {
        // `rope128_tables` builds both `(rc, rs)` f32 tables while `f32_bytes` builds the output.
        return bytes.saturating_mul(3);
    }
    if is_matrix {
        // Mapped source transposed into an owned packed matrix.
        return bytes;
    }
    match name {
        // Mapped verbatim from safetensors (`DFlash2::Weights::pack`).
        "df_pred" | "df_succ" | "df_w_hn" | "df_w_final" => 0,
        _ if name.ends_with("_w_in") || name.ends_with("_w_post") => 0,
        // Small generated/permuted host vectors (`df_dv_ids`, `df_nofix`, norms, conv bases).
        _ => bytes,
    }
}

/// Peak host scratch of streaming DFlash2 weights in address order through `direct_load::in_order`.
// TODO(rusty-bends-overhaul): every contiguous window of up to `direct_load::AHEAD` drafter
// weights fits in the returned byte peak.
fn draft_stage<'a>(weights: impl Iterator<Item = (&'a str, u64, bool)>) -> Stage {
    Stage {
        what: "packing and sending DFlash2 drafter weights",
        keeps: 0,
        scratch: in_order_peak(
            weights.map(|(name, bytes, is_matrix)| draft_item_bytes(name, bytes, is_matrix)),
        ),
    }
}

/// Ordered host-memory stages of a Direct Qwen4 load, derived solely from model geometry,
/// resolved precision, cache state, drafter, vision placement, lane media, and `threads`.
// TODO(rusty-bends-overhaul): every host-kept buffer and transient load allocation across vision,
// target weights/conversions, DFlash2 drafter, and multi-lane media appears in execution order,
// without charging mapped files or adaptive background PLE RAM.
pub(super) fn host_steps(load: &HostLoad<'_>) -> Result<Vec<Stage>, String> {
    let mut steps = Vec::new();
    // 1. Host vision tower (`early_vision`) is loaded before card open and kept throughout.
    if let Some((vs, site @ Site::Host(_))) = load.vision {
        steps.push(qwen_vl_vision_stage(vs, site));
    }
    // 2. Target weights, FP8 conversions, RoPE tables, and upload staging (`packed::each_weight`).
    steps.push(target_weights_stage(
        load.spec,
        load.plan,
        load.fp8_cache,
        load.threads,
    )?);
    // 3. On multi-lane loads, card vision (`setup.load`) precedes DFlash2 (`Lanes::apart`), so
    //    `HostFront` stays kept beside drafter packing. On single-lane loads, DFlash2 precedes card
    //    vision (`Setup::load`).
    let card_vision = load
        .vision
        .and_then(|(vs, site)| matches!(site, Site::Card(_)).then(|| qwen_vl_vision_stage(vs, site)));
    let draft = load.draft.map(|dp| {
        draft_stage(
            dp.weights()
                .map(|(name, _, bytes)| (name, bytes, dp.is_packed_matrix(name))),
        )
    });
    if load.lane_media.is_some() {
        steps.extend(card_vision);
        steps.extend(draft);
    } else {
        steps.extend(draft);
        steps.extend(card_vision);
    }
    Ok(steps)
}

/// Refuses a Direct Qwen4 load if host or cgroup memory cannot satisfy [`host_steps`] plus any
/// `lane_media` shelf, before opening the card (and before loading any host vision encoder).
// TODO(rusty-bends-overhaul): called before card acquisition on every Direct Qwen4 block-verifier,
// multi-lane, and batch entrypoint so insufficient host/cgroup memory fails closed without opening
// the accelerator.
pub(super) fn check_host(load: &HostLoad<'_>) -> Result<(), String> {
    let steps = host_steps(load)?;
    check(&steps, load.lane_media)
}

/// Ordered host-memory stages of the one-row BF16 diagnostic load (`weights::stream`).
// TODO(rusty-bends-overhaul): every owned host buffer made by `weights::stream`, including paired
// tile halves and `KV_CHUNK` RoPE tables, is accounted for alongside `packing::sending(threads)`.
pub(super) fn host_steps_resident(
    plan: &DecodePlan,
    spec: &ModelSpec,
    threads: usize,
) -> Vec<Stage> {
    let rope_one = KV_CHUNK.saturating_mul(ROPE_ROW);
    let sizes: BTreeMap<&str, u64> = plan
        .storage
        .weight_entries()
        .chain(plan.hot.iter().map(|(k, s)| (k.as_str(), s.bytes())))
        .collect();
    let mut made: Vec<[u64; 2]> = sizes
        .iter()
        .map(|(&name, &bytes)| weight_host_alloc(spec, None, name, bytes, None))
        .collect();
    // Paired 512-wide tiles pack a second matrix alongside the primary weight inside `matrices()`.
    for tile in &plan.tiles {
        if let Some((_, second)) = &tile.second {
            if let Some(&bytes) = sizes.get(second.as_str()) {
                made.push(weight_host_alloc(spec, None, second, bytes, None));
            }
        }
    }
    let rope_peak = rope_one.saturating_mul(4);
    let mut stage = packing_stage(
        "packing and sending Qwen4 BF16 weights and RoPE tables",
        made,
        rope_one.saturating_mul(2),
        threads,
    );
    stage.scratch = stage.scratch.max(rope_peak);
    vec![stage]
}

/// Refuses the one-row BF16 diagnostic load if host or cgroup memory cannot satisfy
/// [`host_steps_resident`], before acquiring the card.
// TODO(rusty-bends-overhaul): called before `Lease::acquire_for` in `decode::run`.
pub(super) fn check_resident_host(
    plan: &DecodePlan,
    spec: &ModelSpec,
    threads: usize,
) -> Result<(), String> {
    check(&host_steps_resident(plan, spec, threads), [])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_load::packing::sending;
    use crate::engine::direct_vit::qwen_vl;
    use crate::engine::lane_media::LaneImages;
    use crate::engine::qwen4::direct::decode::resolved_fp8_spec;
    use crate::engine::qwen4::direct::draft::Geometry;
    use crate::engine::qwen4::direct::planner::RowsPlan;
    use crate::engine::qwen4::tests::{drafter_cfg, spec_35b};
    use crate::engine::EngineConfig;
    use crate::hostmem::{peak, HostMemory};
    use crate::vision::host_vit::{HostVision, PackedLinear};

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn qwen4_vision_spec() -> VisionSpec {
        let cfg = r#"{
          "architectures": ["Qwen4MoeForConditionalGeneration"],
          "model_type": "qwen4_moe",
          "image_token_id": 248056,
          "video_token_id": 248057,
          "vision_start_token_id": 248053,
          "vision_end_token_id": 248054,
          "text_config": {
            "rope_parameters": {
              "mrope_interleaved": true,
              "mrope_section": [11, 11, 10],
              "partial_rotary_factor": 0.25,
              "rope_theta": 10000000
            }
          },
          "vision_config": {
            "deepstack_visual_indexes": [],
            "depth": 27,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 1152,
            "in_channels": 3,
            "intermediate_size": 4304,
            "num_heads": 16,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2048,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2
          }
        }"#;
        VisionSpec::from_json(cfg, None).unwrap()
    }

    fn bf16_spec() -> ModelSpec {
        let mut s = spec_35b();
        s.moe_routed = true;
        s
    }

    fn draft_plan_for(spec: &ModelSpec, lmax: u64) -> DraftPlan {
        let mut dc = drafter_cfg();
        dc.nvd = 98_304;
        dc.plan_context(lmax, 64, true);
        DraftPlan::build(spec, &dc, Geometry { rows: 8, lmax }).unwrap()
    }

    fn all_steps(load: &HostLoad<'_>) -> Vec<Stage> {
        let mut steps = host_steps(load).unwrap();
        steps.extend(load.lane_media);
        steps
    }

    fn write_cache_entry(dir: &Path, entry: &str, rows: u64, cols: u64) {
        std::fs::File::create(dir.join(format!("{entry}.w8")))
            .unwrap()
            .set_len(rows * cols)
            .unwrap();
        std::fs::write(
            dir.join(format!("{entry}.scale")),
            1f32.to_le_bytes().repeat(rows as usize),
        )
        .unwrap();
    }

    fn populate_warm_cache(dir: &Path, spec: &ModelSpec, plan: &RowsPlan) {
        let mats = packed::catalog(plan).unwrap();
        for (name, m) in mats {
            if m.code != 1 {
                continue;
            }
            let entry = fp8_entry_name(spec, &name);
            write_cache_entry(dir, &entry, (m.count * m.n) as u64, m.k as u64);
        }
    }

    #[test]
    fn qwen4_35b_precision_cache_and_checkpoint_peaks_reflect_actual_allocations() {
        let dir = std::env::temp_dir().join(format!(
            "gaudium-q4-direct-host-prec-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let threads = 32;
        let bf = bf16_spec();
        let fp8 = resolved_fp8_spec(true);
        let hybrid = resolved_fp8_spec(false);
        let mut native_fp8_as_bf16 = bf.clone();
        native_fp8_as_bf16.fp8_quantized = true;

        let p_bf = RowsPlan::build_ctx(&bf, 1, KV_CHUNK).unwrap();
        let p_fp8 = RowsPlan::build_ctx(&fp8, 1, KV_CHUNK).unwrap();
        let p_hyb = RowsPlan::build_ctx(&hybrid, 1, KV_CHUNK).unwrap();
        let p_nfp8 = RowsPlan::build_ctx(&native_fp8_as_bf16, 1, KV_CHUNK).unwrap();

        let peak_of = |spec: &ModelSpec, plan: &RowsPlan, cache: Option<&Path>| {
            let steps = all_steps(&HostLoad {
                spec,
                plan,
                fp8_cache: cache,
                draft: None,
                vision: None,
                lane_media: None,
                threads,
            });
            (peak(&steps), steps)
        };

        let (bf_peak, bf_steps) = peak_of(&bf, &p_bf, None);
        let (cold_fp8_peak, cold_fp8_steps) = peak_of(&fp8, &p_fp8, None);
        let (cold_hyb_peak, _) = peak_of(&hybrid, &p_hyb, None);
        let (native_bf_peak, _) = peak_of(&native_fp8_as_bf16, &p_nfp8, None);

        assert!(bf_peak.0 > sending(threads) + 80 * MIB, "{bf_peak:?}");
        assert!(bf_peak.0 < 2500 * MIB, "BF16 should not charge mapped experts or PLE: {bf_peak:?}");

        assert!(
            cold_fp8_peak.0 >= bf_peak.0 + 900 * MIB,
            "cold FP8 {cold_fp8_peak:?} vs BF16 {bf_peak:?}"
        );
        assert!(
            cold_hyb_peak.0 >= bf_peak.0 + 900 * MIB,
            "cold hybrid {cold_hyb_peak:?} vs BF16 {bf_peak:?}"
        );
        assert!(
            native_bf_peak.0 >= cold_fp8_peak.0 + 900 * MIB,
            "native FP8->BF16 {native_bf_peak:?} vs cold FP8 {cold_fp8_peak:?}"
        );

        assert_eq!(peak_of(&fp8, &p_fp8, Some(&dir)).0 .0, cold_fp8_peak.0);

        populate_warm_cache(&dir, &fp8, &p_fp8);
        let (warm_fp8_peak, warm_fp8_steps) = peak_of(&fp8, &p_fp8, Some(&dir));
        let (warm_hyb_peak, _) = peak_of(&hybrid, &p_hyb, Some(&dir));
        assert!(warm_fp8_peak.0 + 900 * MIB < cold_fp8_peak.0);
        assert!(warm_hyb_peak.0 + 900 * MIB < cold_hyb_peak.0);
        assert!(warm_hyb_peak.0 > warm_fp8_peak.0);

        std::fs::remove_file(dir.join("L0_EW12.scale")).unwrap();
        let (one_miss_peak, _) = peak_of(&fp8, &p_fp8, Some(&dir));
        assert!(one_miss_peak.0 >= warm_fp8_peak.0 + 500 * MIB);

        for (need, steps) in [
            (bf_peak.0, bf_steps),
            (cold_fp8_peak.0, cold_fp8_steps),
            (warm_fp8_peak.0, warm_fp8_steps),
        ] {
            assert_eq!(HostMemory::of_host(need).admit_load(&steps), Ok(()));
            let err = HostMemory::of_host(need - 1).admit_load(&steps).unwrap_err();
            assert!(err.contains("Qwen4 weights and RoPE tables"), "{err}");
        }

        let ple_table_bytes = 38 * GIB + 150 * MIB;
        assert!(!crate::hostmem::share(24 * GIB, ple_table_bytes, 0, false).0);
        assert_eq!(HostMemory::of_host(4 * GIB).admit_load(&peak_of(&bf, &p_bf, None).1), Ok(()));
        assert_eq!(HostMemory::of_host(4 * GIB).admit_load(&peak_of(&fp8, &p_fp8, None).1), Ok(()));
        let tight_cgroup = HostMemory {
            host_available: 64 * GIB,
            groups: vec![crate::hostmem::Group {
                limit: Some(2 * GIB),
                high: None,
                in_use: Some(512 * MIB),
            }],
            unread: None,
        };
        assert!(tight_cgroup.admit_load(&peak_of(&fp8, &p_fp8, None).1).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn long_context_rope_tables_and_drafter_scaling_are_accounted_for() {
        let bf = bf16_spec();
        let p_4k = RowsPlan::build_ctx(&bf, 1, 4_096).unwrap();
        let p_256k = RowsPlan::build_ctx(&bf, 1, 262_144).unwrap();
        let p_1m = RowsPlan::build_ctx(&bf, 1, 1_048_576).unwrap();

        let target_only = |plan: &RowsPlan, threads| {
            let steps = all_steps(&HostLoad {
                spec: &bf,
                plan,
                fp8_cache: None,
                draft: None,
                vision: None,
                lane_media: None,
                threads,
            });
            peak(&steps)
        };

        let p4 = target_only(&p_4k, 32).0;
        let p256 = target_only(&p_256k, 32).0;
        let p1m = target_only(&p_1m, 32).0;
        assert!(p256 >= p4 + 250 * MIB, "{p256} vs {p4}");
        assert!(p1m >= p256 + 760 * MIB, "{p1m} vs {p256}");

        let dp_4k = draft_plan_for(&bf, 4_096);
        let no_draft_1t = target_only(&p_4k, 1).0;
        let with_draft_1t_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &p_4k,
            fp8_cache: None,
            draft: Some(&dp_4k),
            vision: None,
            lane_media: None,
            threads: 1,
        });
        let (draft_peak, draft_who) = peak(&with_draft_1t_steps);
        assert!(draft_peak > no_draft_1t && draft_peak >= 768 * MIB);
        assert!(draft_who.contains("DFlash2"), "{draft_who}");
        assert_eq!(HostMemory::of_host(draft_peak).admit_load(&with_draft_1t_steps), Ok(()));
        assert!(HostMemory::of_host(draft_peak - 1).admit_load(&with_draft_1t_steps).is_err());

        let dp_1m = draft_plan_for(&bf, 1_048_576);
        let d1m_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &p_1m,
            fp8_cache: None,
            draft: Some(&dp_1m),
            vision: None,
            lane_media: None,
            threads: 32,
        });
        let (d1m_peak, d1m_who) = peak(&d1m_steps);
        assert!(d1m_peak >= 3 * GIB && d1m_who.contains("DFlash2"), "{d1m_peak} {d1m_who}");
    }

    #[test]
    fn vision_card_host_and_multilane_image_shelf_account_for_kept_and_scratch() {
        let bf = bf16_spec();
        let plan = RowsPlan::build_ctx(&bf, 1, KV_CHUNK).unwrap();
        let vs = qwen4_vision_spec();
        let card_site = Site::Card(qwen_vl::tower(&vs, 8192).unwrap());
        let host_site = Site::Host(0);
        let threads = 16;

        let text_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &plan,
            fp8_cache: None,
            draft: None,
            vision: None,
            lane_media: None,
            threads,
        });
        let card_1lane_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &plan,
            fp8_cache: None,
            draft: None,
            vision: Some((&vs, &card_site)),
            lane_media: None,
            threads,
        });
        let host_1lane_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &plan,
            fp8_cache: None,
            draft: None,
            vision: Some((&vs, &host_site)),
            lane_media: None,
            threads,
        });

        let text_peak = peak(&text_steps).0;
        let card_peak = peak(&card_1lane_steps).0;
        let host_peak = peak(&host_1lane_steps).0;
        let host_vit = HostVision::stage(&vs);

        assert_eq!(host_peak, host_vit.keeps + text_peak);
        assert!(host_peak > card_peak + 500 * MIB, "host {host_peak} vs card {card_peak}");
        assert!(card_peak >= text_peak);
        let card_stage = card_1lane_steps
            .iter()
            .find(|s| s.what == "uploading the vision tower")
            .unwrap();
        let expected_front = PackedLinear::bytes_of(vs.hidden, vs.patch_row())
            + vs.n_pos * vs.hidden * 2
            + vs.out_hidden * 4;
        assert_eq!(card_stage.keeps, expected_front);
        assert!(card_stage.scratch > 90 * MIB && card_stage.scratch < 200 * MIB, "{card_stage:?}");

        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        cfg.lanes = 4;
        cfg.max_ctx = 131_072;
        cfg.vision_max_patches = 8192;
        cfg.vision_max_tokens = 131_072;
        let shelf = LaneImages::stage(&cfg, &vs);
        assert!(shelf.keeps >= 2 * GIB, "131072 image tokens shelf should be at least 2 GiB: {shelf:?}");

        let multi_card_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &plan,
            fp8_cache: None,
            draft: None,
            vision: Some((&vs, &card_site)),
            lane_media: Some(shelf),
            threads,
        });
        let multi_host_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &plan,
            fp8_cache: None,
            draft: None,
            vision: Some((&vs, &host_site)),
            lane_media: Some(shelf),
            threads,
        });

        let multi_card_peak = peak(&multi_card_steps);
        let multi_host_peak = peak(&multi_host_steps);
        assert_eq!(multi_card_peak.0, card_stage.keeps + shelf.keeps);
        assert_eq!(multi_card_peak.1, shelf.what);
        assert_eq!(multi_host_peak.0, host_vit.keeps + shelf.keeps);
        assert_eq!(multi_host_peak.1, shelf.what);

        assert_eq!(HostMemory::of_host(multi_host_peak.0).admit_load(&multi_host_steps), Ok(()));
        assert!(HostMemory::of_host(multi_host_peak.0 - 1).admit_load(&multi_host_steps).is_err());

        let dp = draft_plan_for(&bf, KV_CHUNK);
        let small_shelf = LaneImages::stage(
            &EngineConfig {
                lanes: 4,
                max_ctx: KV_CHUNK,
                vision_max_patches: 2048,
                vision_max_tokens: 512,
                ..EngineConfig::new("model".into(), "kernels".into())
            },
            &vs,
        );
        let multi_draft_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &plan,
            fp8_cache: None,
            draft: Some(&dp),
            vision: Some((&vs, &card_site)),
            lane_media: Some(small_shelf),
            threads: 1,
        });
        let single_draft_steps = all_steps(&HostLoad {
            spec: &bf,
            plan: &plan,
            fp8_cache: None,
            draft: Some(&dp),
            vision: Some((&vs, &card_site)),
            lane_media: None,
            threads: 1,
        });
        assert_eq!(
            peak(&multi_draft_steps).0,
            peak(&single_draft_steps).0 + card_stage.keeps
        );
    }

    #[test]
    fn resident_one_row_diagnostic_path_accounts_for_bf16_packing_and_admits_cleanly() {
        let bf = bf16_spec();
        let (plan, _) = DecodePlan::token(&bf).unwrap();
        let steps = host_steps_resident(&plan, &bf, 32);
        let (need, who) = peak(&steps);
        assert!(need > sending(32) + 80 * MIB && need < 2500 * MIB, "{need} {who}");
        assert_eq!(HostMemory::of_host(need).admit_load(&steps), Ok(()));
        assert!(HostMemory::of_host(need - 1).admit_load(&steps).is_err());
    }
}

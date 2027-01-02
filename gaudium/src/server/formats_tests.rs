//! The table of formats against the checks of a server start, and a choice on its way from the model
//! screen to the next start.
use super::embed_http_tests::build_embed_harness;
use super::*;
use crate::engine::load_formats::{self as table, Cache, Kind, Support, Weights};
use crate::json::JsonValue;
use crate::server::formats::{self, Choice, Drafter};
use crate::server::registry::{publish, restore_from};
use std::fs;
use std::sync::OnceLock;

struct Model {
    id: String,
    family: ModelFamily,
    drafters: Vec<(Kind, Drafter)>,
}

struct Site {
    dir: PathBuf,
    cfg: ServerConfig,
    models: Vec<Model>,
}

fn block_drafter(hidden: u64, inter: u64, layers: u64, taps: &str) -> String {
    format!(
        r#"{{"architectures": ["DFlash2DraftModel"], "is_causal": false, "hidden_size": {hidden}, "vocab_size": VOCAB, "num_hidden_layers": {layers},
        "intermediate_size": {inter}, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-06,
        "rope_theta": 10000000, "sliding_window": 2048, "use_sliding_window": true,
        "dflash_config": {{"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "mask_token_id": 248070, "selector_rank": 256,
        "selector_top_k": 16, "target_layer_ids": {taps}}}}}"#
    )
}

/// The drafter made for the 31B Gemma 4, as its `config.json` describes it.
pub(super) const GEMMA_ASSISTANT: &str = r#"{"architectures": ["Gemma4AssistantForCausalLM"], "backbone_hidden_size": 5376, "centroid_intermediate_top_k": 32,
"model_type": "gemma4_assistant", "num_centroids": 2048, "tie_word_embeddings": true, "use_ordered_embeddings": false,
"text_config": {"_name_or_path": "", "architectures": null, "attention_bias": false, "attention_k_eq_v": true,
"chunk_size_feed_forward": 0, "enable_moe_block": false, "final_logit_softcapping": null, "global_head_dim": 512, "head_dim":
256, "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 1024, "hidden_size_per_layer_input": 0, "intermediate_size":
8192, "is_encoder_decoder": false, "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
"full_attention"], "model_type": "gemma4_text", "moe_intermediate_size": null, "num_attention_heads": 32, "num_experts": null,
"num_global_key_value_heads": 4, "num_hidden_layers": 4, "num_key_value_heads": 16, "num_kv_shared_layers": 4,
"output_attentions": false, "output_hidden_states": false, "problem_type": null, "return_dict": true, "rms_norm_eps": 1e-06,
"rope_parameters": {"full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
"sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}, "sliding_window": 1024, "tie_word_embeddings": true,
"top_k_experts": null, "use_bidirectional_attention": null, "use_double_wide_mlp": false, "vocab_size": 262144,
"vocab_size_per_layer_input": 0}}"#;

/// One checkpoint description of every family with a Direct engine, its drafters and a table of scales for
/// every matrix, each served with one slot and with four. No weights: the checks of a start read none.
fn site() -> &'static Site {
    static SITE: OnceLock<Site> = OnceLock::new();
    SITE.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("gaudium-formats-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let put = |name: &str, config: &str| {
            fs::create_dir_all(dir.join(name)).unwrap();
            fs::write(dir.join(name).join("config.json"), config).unwrap();
            dir.join(name)
        };
        let h6 = dir.join("h6");
        // Exercise both Holo4 exports through the same alias, lane and drafter matrix.
        put("q38", &holo4_tests::config(false));
        put("q3", r#"{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "attention_bias": false, "hidden_size": 4096,
            "intermediate_size": 12288, "num_hidden_layers": 36, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128,
            "vocab_size": 151936, "max_position_embeddings": 40960, "rms_norm_eps": 1e-6, "rope_scaling": null, "rope_theta": 1000000,
            "sliding_window": null, "tie_word_embeddings": false, "eos_token_id": 151645, "bos_token_id": 151643}"#);
        fs::write(&h6, b"h6").unwrap();
        put("q36", &holo4_tests::config(true));
        crate::engine::qwen4::direct::fp8_request(&dir.join("q4"));
        put("glimmer", &crate::engine::muse_glimmer::tests::glimmer_15_config());
        put("gemma", &crate::engine::gemma4::tests::b31_config().replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1));
        put("inkling", crate::engine::inkling2::vision::tests::CONFIG);
        let vocab = |s: String| s.replace("VOCAB", "248320");
        let spine = Drafter::File(put("q38-dspine", crate::engine::qwen3::spec::dspine_tests::DSPINE_27B));
        let q38_flash = Drafter::File(put("q38-dflash2", &vocab(block_drafter(5120, 17408, 5, "[5, 19, 33, 47, 61]"))));
        let q3_spine = Drafter::File(put("q3-dspine", crate::engine::qwen3::spec::dspine::tests::CFG_8B));
        let q3_flash = block_drafter(4096, 12288, 5, "[1, 9, 17, 25, 33]").replace("VOCAB", "151936").replace("248070", "151669");
        let q3_flash = Drafter::File(put("q3-dflash2", &q3_flash));
        let q36_flash = Drafter::File(put("q36-dflash2", &vocab(block_drafter(2048, 6144, 6, "[1, 6, 11, 16, 22, 27, 32, 37]"))));
        let q4_flash = vocab(block_drafter(2048, 6144, 5, "[19, 23, 27, 31, 35]")).replace(r#""is_causal": false"#, r#""is_causal": true"#)
            .replace(r#""num_attention_heads": 32, "num_key_value_heads": 8"#, r#""num_attention_heads": 16, "num_key_value_heads": 2"#).replace("248070", "248077");
        let q4_flash = put("q4-dflash2", &q4_flash);
        crate::engine::qwen4::direct::draft_headers(&q4_flash, None);
        let q4_flash = Drafter::File(q4_flash);
        let assistant = put("glimmer-assistant", r#"{"architectures": ["DFlash2DraftModel"], "model_type": "qwen3", "hidden_size": 6656, "intermediate_size": 19968,
            "num_hidden_layers": 5, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-05, "vocab_size": 202048,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "is_causal": false, "sliding_window": 2048, "use_sliding_window": true,
            "dflash_config": {"block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49], "conv_kernel_size": 2,
            "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16}}"#);
        crate::engine::muse_glimmer::direct::draft_headers(&assistant);
        let glimmer_flash = Drafter::File(assistant);
        let gemma_flash = Drafter::File(put("gemma-dflash2", crate::engine::gemma4::spec::dflash::tests::CFG_31B));
        let gemma_draft = Drafter::File(put("gemma-assistant", GEMMA_ASSISTANT));
        let families = [
            ("q3", ModelFamily::Qwen3, vec![(Kind::DFlash2, q3_flash), (Kind::DSpine, q3_spine), (Kind::Mtp, Drafter::Own)]),
            ("q38", ModelFamily::Qwen35Dense, vec![(Kind::DFlash2, q38_flash.clone()), (Kind::DSpine, spine.clone()), (Kind::Mtp, Drafter::Own)]),
            ("q36", ModelFamily::Qwen35Moe, vec![(Kind::DFlash2, q36_flash), (Kind::DSpine, spine.clone()), (Kind::Mtp, Drafter::Own)]),
            ("q4", ModelFamily::Qwen4Moe, vec![(Kind::DFlash2, q4_flash), (Kind::DSpine, spine.clone()), (Kind::Mtp, Drafter::Own)]),
            ("glimmer", ModelFamily::MuseGlimmer, vec![(Kind::DFlash2, glimmer_flash), (Kind::DSpine, spine.clone()), (Kind::Mtp, Drafter::Own)]),
            ("gemma", ModelFamily::Gemma4, vec![(Kind::DFlash2, gemma_flash), (Kind::DSpine, spine.clone()), (Kind::Mtp, gemma_draft)]),
            ("inkling", ModelFamily::Inkling2, vec![(Kind::DFlash2, q38_flash), (Kind::DSpine, spine), (Kind::Mtp, Drafter::Own)]),
        ];
        for name in ["q3-dspine", "q38-dspine"] {
            crate::engine::shared::drafts::dspine::write_test_headers(&dir.join(name), None, None);
        }
        for name in ["q3-dflash2", "q38-dflash2", "q36-dflash2"] {
            crate::engine::shared::drafts::dflash2::write_test_headers(&dir.join(name), None, None);
        }
        let e = build_embed_harness(&[("first", true, Some("last"))], 4096, 64, 1, Vec::new(), None);
        let mut cfg = e.h.state.cfg.clone();
        cfg.mock_engine = None;
        if let Some(kernels) = std::env::var_os("GAUDIUM_KERNELS") {
            cfg.kernels_dir = kernels.into();
        }
        (cfg.models, cfg.per_model, cfg.vision, cfg.prefix_slots) = (Vec::new(), Vec::new(), false, 0);
        let mut models = Vec::new();
        for (name, family, drafters) in families {
            let scales = dir.join(format!("{name}.scales"));
            let layers = crate::engine::model_spec(&dir.join(name)).unwrap().n_layers;
            let sites = ["h", "core", "h2", "m", "ms", "me"];
            let text: String = (0..layers).flat_map(|l| sites.map(|s| format!("L{l}_{s} 2 30.0 1.0\n"))).collect();
            fs::write(&scales, text).unwrap();
            // (the experts of Qwen3.6 share a launch by the count of slots)
            let counts: &[u64] = if name == "q36" { &[1, 3, 4] } else { &[1, 4] };
            for &lanes in counts {
                let id = format!("formats-{name}-{lanes}");
                cfg.models.push(ModelSpecEntry { id: id.clone(), dir: dir.join(name) });
                let own = ModelRunOptions {
                    parallel: Some(lanes),
                    max_ctx: Some(lanes * 8192),
                    precision: Some(crate::engine::fp8_graph::WeightPrecision::Bf16),
                    fp8_act: None,
                    ..Default::default()
                };
                cfg.per_model.push((id.clone(), own));
                models.push(Model { id, family, drafters: drafters.clone() });
            }
            // a name of the same files that brings the scales, as a server with an FP8 name has one (Glimmer needs
            // no table, Inkling 2 takes none)
            let (precision, scales) = match name {
                "glimmer" | "inkling" => (crate::engine::fp8_graph::WeightPrecision::Bf16, None),
                _ => (crate::engine::fp8_graph::WeightPrecision::Fp8, Some(scales)),
            };
            let id = format!("formats-{name}-scales");
            cfg.models.push(ModelSpecEntry { id: id.clone(), dir: dir.join(name) });
            // (one slot of Qwen4 is planned with the kernel files at hand, several without)
            let lanes = if name == "q4" { 4 } else { 1 };
            let own = ModelRunOptions { max_ctx: Some(lanes * 8192), parallel: Some(lanes), precision: Some(precision), fp8_act: scales, ..Default::default() };
            cfg.per_model.push((id, own));
        }
        let of = |place: usize| cfg.models.iter().map(|m| m.id.clone()).filter(|id| {
            let name = id.split('-').nth(1).unwrap();
            place == match name { "q4" => 1, "glimmer" => 2, "gemma" => 3, "inkling" => 4, _ => 0 }
        }).collect::<Vec<_>>();
        direct::select_for_tests(std::array::from_fn(of), h6);
        Site { dir, cfg, models }
    })
}

/// A family that learns a format, or loses one, without the table fails here, and so does a line of the
/// table without an engine behind it.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn the_table_of_formats_is_what_a_server_start_takes() {
    let site = site();
    let mut asked = Vec::new();
    for m in &site.models {
        for weights in Weights::ALL.into_iter().filter(|w| w.precision().is_some()) {
            for cache in Cache::ALL {
                asked.push((m, None, Choice { parts: Default::default(), head_fp8: false, weights, cache, drafter: Drafter::None, draft_fp8: None }));
                // (a drafter meets each format of the weights and of the cache once, not every pair)
                let pairs = [(Weights::Bf16, Cache::Bf16), (Weights::Fp8, Cache::Bf16), (Weights::Fp8, Cache::Bf16Fp8), (Weights::Fp8Experts, Cache::Bf16)];
                for (kind, drafter) in m.drafters.iter().filter(|_| pairs.contains(&(weights, cache))) {
                    for fp8 in [false, true] {
                        asked.push((m, Some(*kind), Choice { parts: Default::default(), head_fp8: false, weights, cache, drafter: drafter.clone(), draft_fp8: Some(fp8) }));
                    }
                }
            }
        }
    }
    let wrong = formats::each(&asked, |(m, kind, c)| {
        let (_, shape) = formats::shape_of(&site.cfg, &m.id).unwrap();
        assert_eq!(shape.family, m.family);
        let own = m.drafters.iter().any(|(k, d)| *k == Kind::Mtp && *d == Drafter::Own);
        let mut parts = vec![table::weights(&shape, c.weights), table::cache(&shape, c.cache, c.weights)];
        parts.extend(kind.map(|k| table::drafter(&shape, k, own)));
        parts.extend(kind.zip(c.draft_fp8).and_then(|(k, fp8)| table::draft_format(&shape, k, fp8, c.weights)));
        let settled = kind.zip(c.draft_fp8).is_some_and(|(k, fp8)| table::draft_format(&shape, k, fp8, c.weights).is_none());
        let built = parts.iter().all(|p| *p == Support::Built)
            && (!settled
                || formats::with(&site.cfg, &m.id, c)
                    .ok()
                    .and_then(|cfg| formats::current(&cfg, &m.id))
                    .is_some_and(|(got, _)| got.draft_fp8 == c.draft_fp8));
        #[cfg(not(feature = "openrattle-native"))]
        let start = std::panic::catch_unwind(|| formats::admit(&site.cfg, &m.id, c, None))
            .unwrap_or_else(|_| Err(direct::Refusal::Other("a panic, see above".into())));
        #[cfg(feature = "openrattle-native")]
        let start = formats::admit(&site.cfg, &m.id, c, None);
        // A start of Inkling 2, or of one slot of Qwen4, reads weights or kernel files, which these checkpoints
        // do not have, before or behind the check of its formats: that check is then asked by itself. Of the
        // drafters of Qwen4 it says nothing.
        let takes = match &start {
            Ok(_) | Err(direct::Refusal::Room(_)) => true,
            Err(direct::Refusal::Other(e)) if e.contains("No such file") && !e.contains("activation-scale table") => {
                let silent = m.family == ModelFamily::Qwen4Moe && kind.is_some();
                let judged = || formats::judged(&formats::with(&site.cfg, &m.id, c).ok()?, &m.id).ok();
                if silent { built } else { judged().is_some_and(|(got, _)| got == *c) }
            }
            Err(direct::Refusal::Other(_)) => false,
        };
        // the check that plans nothing never says other formats than the plan
        if let (Ok(a), Ok((got, _))) = (&start, formats::with(&site.cfg, &m.id, c).and_then(|cfg| formats::judged(&cfg, &m.id))) {
            assert_eq!(a.choice, got, "{}", m.id);
        }
        (built != takes).then(|| format!("{} {}: the table {parts:?}, a start {:?}", m.id, formats::label(c, *kind), start.err()))
    });
    let wrong: Vec<_> = wrong.into_iter().flatten().collect();
    assert!(wrong.is_empty(), "{} of {} choices:\n{}", wrong.len(), asked.len(), wrong.join("\n"));
}

/// A part of a load has the format that its option names, and BF16 where no option names it (these files are
/// in BF16): with every count of slots, every context and every size of card alike. A start that cannot have
/// it is refused with a reason. This is the settling of the formats alone, for every pair of options; the plan
/// and the worker of a load follow it in [`a_format_that_is_named_is_planned_and_told_to_the_worker`].
// No number format is a function of slots, cards, context or free memory, and one
// that was named is the one that runs or the load is refused.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn no_layout_and_no_other_format_moves_a_format() {
    use crate::engine::{direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES}, fp8_graph::WeightPrecision};
    let site = site();
    let card = |bytes| TestFixture::from_cards(&[("01:00.0", 0, Some(bytes))], Ok(Some("/dev/accel/accel_controlD0".into())));
    let layouts = [(1, 4096), (1, 32_768), (1, 262_144), (2, 8192), (3, 8192), (4, 32_768), (8, 4096), (16, 16_384)];
    let places: Vec<_> = site.models.iter().filter(|m| m.id.ends_with("-1"))
        .flat_map(|m| layouts.iter().flat_map(move |&(slots, ctx)| [TEST_CARD_BYTES, 64 << 30, 32 << 30].map(|bytes| (m, slots, ctx, bytes))))
        .collect();
    let named = |c: Cache| crate::core::kv_cache::parse_kv_cache(c.word()).unwrap();
    let seen = formats::each(&places, |&(m, slots, ctx, bytes)| {
        with_test_probes(card(bytes), || {
            let name = m.id.split('-').nth(1).unwrap();
            let scales = Some(site.dir.join(format!("{name}.scales"))).filter(|_| !["glimmer", "inkling"].contains(&name));
            let mut cfg = site.cfg.clone();
            cfg.models.retain(|e| e.id == m.id);
            let (mut wrong, mut ran) = (Vec::new(), Vec::new());
            let weights = std::iter::once(None).chain(Weights::ALL.into_iter().filter(|w| w.precision().is_some()).map(Some));
            for (weights, table) in weights.flat_map(|w| {
                // (a table of scales names no format: a load that names none may have one)
                let tables = if w.is_none() { vec![None, scales.clone()] } else { vec![scales.clone().filter(|_| w.and_then(Weights::precision).is_some_and(WeightPrecision::converts))] };
                tables.into_iter().map(move |t| (w, t))
            }) {
                for cache in std::iter::once(None).chain(Cache::ALL.map(Some)) {
                    let drafts = m.drafters.iter().flat_map(|(_, d)| [None, Some(false), Some(true)].map(|fp8| (d.clone(), fp8)));
                    for (drafter, draft_fp8) in std::iter::once((Drafter::None, None)).chain(drafts) {
                        let (kv_dtype, kv_fp8_values) = cache.map_or((None, None), |c| { let (d, v) = named(c); (Some(d), v) });
                        let own = ModelRunOptions {
                            parallel: Some(slots), max_ctx: Some(slots * ctx), precision: weights.and_then(Weights::precision), fp8_act: table.clone(),
                            kv_dtype, kv_fp8_values, draft_fp8, own_mtp: drafter == Drafter::Own,
                            draft_model: if let Drafter::File(p) = &drafter { Some(p.clone()) } else { None },
                            ..Default::default()
                        };
                        cfg.per_model = vec![(m.id.clone(), own)];
                        let what = format!(
                            "{name}, {slots} x {ctx}, {} GiB, weights {weights:?}{}, cache {cache:?}, {drafter:?} {draft_fp8:?}",
                            bytes >> 30, if table.is_some() { " with scales" } else { "" }
                        );
                        match formats::judged(&cfg, &m.id) {
                            // (a reason is a sentence of its own, not a word or a bare error of the system)
                            Err(e) if e.split_whitespace().count() < 5 || e.contains("os error") => wrong.push(format!("{what}: refused with {e:?}")),
                            Err(_) => {}
                            Ok((got, _)) => {
                                let want = (weights.unwrap_or(Weights::Bf16), cache.unwrap_or(Cache::Bf16), (drafter != Drafter::None).then(|| draft_fp8 == Some(true)));
                                if (got.weights, got.cache, got.draft_fp8) != want {
                                    wrong.push(format!("{what}: runs {:?} {:?} {:?}", got.weights, got.cache, got.draft_fp8));
                                }
                                ran.push((name, weights, cache, drafter != Drafter::None));
                            }
                        }
                    }
                }
            }
            (wrong, ran)
        })
    });
    let wrong: Vec<_> = seen.iter().flat_map(|(w, _)| w.iter().map(String::as_str)).collect();
    assert!(wrong.is_empty(), "{} loads run a format nobody named:\n{}", wrong.len(), wrong[..wrong.len().min(60)].join("\n"));
    for name in ["q3", "q38", "q36", "q4", "glimmer", "gemma", "inkling"] {
        assert!(seen.iter().any(|(_, ran)| ran.contains(&(name, None, None, false))), "{name} loads with nothing named");
    }
    // what each family runs with its options named, beside what it runs with none
    let fp8 = (Some(Weights::Fp8), Some(Cache::Bf16));
    let values = (Some(Weights::Fp8), Some(Cache::Bf16Fp8));
    for (name, (weights, cache), drafts) in [
        ("q3", fp8, true), ("q3", values, true), ("q38", fp8, true), ("q38", values, true), ("q36", fp8, true), ("q36", values, true),
        ("glimmer", fp8, true), ("glimmer", values, true), ("gemma", fp8, true), ("gemma", (Some(Weights::Fp8), Some(Cache::Fp8)), false),
    ] {
        let ran = |d| seen.iter().any(|(_, ran)| ran.contains(&(name, weights, cache, d)));
        assert!(ran(false) && (!drafts || ran(true)), "{name} loads with {weights:?} and {cache:?} named");
    }
    let count: usize = seen.iter().map(|(_, ran)| ran.len()).sum();
    assert!(count > 1000, "{count} loads");
}

/// A checkpoint that is stored in FP8 loads in FP8 where nothing is named, and brings no other part along: with
/// every count of slots and context.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_checkpoint_in_fp8_brings_no_other_part_in_fp8_along() {
    let site = site();
    let mut ran = Vec::new();
    for name in ["q3", "q38", "q36"] {
        let m = site.models.iter().find(|m| m.id == format!("formats-{name}-1")).unwrap();
        let dir = site.dir.join(format!("{name}-stored-fp8"));
        fs::create_dir_all(&dir).unwrap();
        let config = fs::read_to_string(site.dir.join(name).join("config.json")).unwrap();
        let stored = r#"{"quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8", "weight_block_size": [128, 128]},"#;
        fs::write(dir.join("config.json"), format!("{stored}{}", config.trim_start().strip_prefix('{').unwrap())).unwrap();
        assert!(crate::engine::model_spec(&dir).unwrap().fp8_quantized, "{name}");
        let flash = m.drafters.iter().find(|(k, _)| *k == Kind::DFlash2).unwrap().1.clone();
        let Drafter::File(flash) = flash else { unreachable!() };
        for (slots, ctx) in [(1u64, 8192u64), (1, 32_768), (3, 8192), (4, 32_768)] {
            for (weights, cache, draft) in [
                (None, None, None), (Some(Weights::Fp8), None, None), (None, Some(Cache::Bf16Fp8), None),
                (None, None, Some(None)), (None, None, Some(Some(true))), (Some(Weights::Bf16), None, None),
            ] {
                let mut cfg = site.cfg.clone();
                cfg.models = vec![ModelSpecEntry { id: m.id.clone(), dir: dir.clone() }];
                let (kv_dtype, kv_fp8_values) = cache.map_or((None, None), |c: Cache| crate::core::kv_cache::parse_kv_cache(c.word()).map(|(d, v)| (Some(d), v)).unwrap());
                let own = ModelRunOptions {
                    parallel: Some(slots), max_ctx: Some(slots * ctx), precision: weights.and_then(Weights::precision), kv_dtype, kv_fp8_values,
                    fp8_act: (weights != Some(Weights::Bf16)).then(|| site.dir.join(format!("{name}.scales"))),
                    draft_model: draft.map(|_| flash.clone()), draft_fp8: draft.flatten(), ..Default::default()
                };
                cfg.per_model = vec![(m.id.clone(), own)];
                let what = format!("{name} stored in FP8, {slots} x {ctx}, weights {weights:?}, cache {cache:?}, drafter {draft:?}");
                match formats::judged(&cfg, &m.id) {
                    Ok((got, _)) => {
                        let want = (weights.unwrap_or(Weights::Fp8), cache.unwrap_or(Cache::Bf16), draft.map(|fp8| fp8 == Some(true)));
                        assert_eq!((got.weights, got.cache, got.draft_fp8), want, "{what}");
                        ran.push((name, slots, weights, cache, draft));
                    }
                    Err(e) => assert!(weights == Some(Weights::Bf16) && e.split_whitespace().count() >= 5, "{what}: {e}"),
                }
            }
        }
    }
    assert!(ran.len() >= 60, "{} loads", ran.len());
}

/// The formats that are named pass the whole way of a start: the admission of the server, the memory plan of
/// the family's own planner, and the words that the worker reads. The plan has the size of these formats, and
/// a worker that settles what it was told settles on the same ones.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_format_that_is_named_is_planned_and_told_to_the_worker() {
    use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
    let site = site();
    let card = || TestFixture::from_cards(&[("01:00.0", 0, Some(TEST_CARD_BYTES))], Ok(Some("/dev/accel/accel_controlD0".into())));
    type Named = (Option<Weights>, Option<Cache>, Option<(Kind, Option<bool>)>);
    let (bf16, fp8) = (Some(Weights::Bf16), Some(Weights::Fp8));
    // nothing named; FP8 weights alone, which bring nothing else along; and each part named
    let plain: [Named; 4] = [(None, None, None), (bf16, Some(Cache::Bf16), None), (fp8, None, None), (fp8, Some(Cache::Bf16Fp8), None)];
    let block = |fp8| Some((Kind::DFlash2, fp8));
    let drafted: [Named; 5] = [
        (None, None, block(None)), (fp8, Some(Cache::Bf16Fp8), block(None)), (fp8, Some(Cache::Bf16Fp8), block(Some(false))),
        (fp8, Some(Cache::Bf16Fp8), block(Some(true))), (fp8, None, block(Some(true))),
    ];
    let spine: Named = (fp8, Some(Cache::Bf16Fp8), Some((Kind::DSpine, Some(true))));
    let keys: Named = (fp8, Some(Cache::Fp8), None);
    let mut asked = Vec::new();
    for name in ["q3", "q38", "q36", "glimmer", "gemma"] {
        let m = site.models.iter().find(|m| m.id == format!("formats-{name}-1")).unwrap();
        for (slots, ctx) in [(1u64, 32_768u64), (4, 8192)] {
            // (Gemma 4 keeps its values in FP8 only together with the keys, and several lanes draft with its assistant)
            let own = Some((if slots == 1 { Kind::DFlash2 } else { Kind::Mtp }, None));
            let all: Vec<Named> = match name {
                "gemma" => vec![plain[0], plain[1], plain[2], keys, (None, None, own), (fp8, None, own)],
                "q3" | "q38" => plain.into_iter().chain(drafted).chain([spine]).collect(),
                _ => plain.into_iter().chain(drafted).collect(),
            };
            asked.extend(all.into_iter().map(|named| (name, m, slots, ctx, named)));
        }
    }
    let seen = formats::each(&asked, |&(name, m, slots, ctx, (weights, cache, draft))| {
        let what = format!("{name}, {slots} x {ctx}, weights {weights:?}, cache {cache:?}, drafter {draft:?}");
        let mut cfg = site.cfg.clone();
        cfg.models.retain(|e| e.id == m.id);
        let (kv_dtype, kv_fp8_values) = cache.map_or((None, None), |c| crate::core::kv_cache::parse_kv_cache(c.word()).map(|(d, v)| (Some(d), v)).unwrap());
        let folder = draft.map(|(kind, _)| m.drafters.iter().find(|(k, _)| *k == kind).unwrap().1.clone());
        let own = ModelRunOptions {
            parallel: Some(slots), max_ctx: Some(slots * ctx), precision: weights.and_then(Weights::precision), kv_dtype, kv_fp8_values,
            fp8_act: (weights == Some(Weights::Fp8) && name != "glimmer").then(|| site.dir.join(format!("{name}.scales"))),
            draft_model: folder.map(|d| match d { Drafter::File(p) => p, _ => unreachable!() }),
            draft_fp8: draft.and_then(|(_, fp8)| fp8),
            ..Default::default()
        };
        cfg.per_model = vec![(m.id.clone(), own)];
        let want = (weights.unwrap_or(Weights::Bf16), cache.unwrap_or(Cache::Bf16), draft.map(|(k, _)| k), draft.map(|(_, fp8)| fp8 == Some(true)));
        let of = |l: table::Loaded| (l.weights, l.cache, l.drafter, l.draft_fp8);
        with_test_probes(card(), || {
            let plan = direct::plan(&mut cfg, &m.id, Some(TEST_CARD_BYTES)).unwrap().map_err(|e| format!("{what}: {}", e.text()))?;
            let planned = table::loaded(&plan.engine).map(of).map_err(|e| format!("{what}: planned, {e}"))?;
            if planned != want {
                return Err(format!("{what}: planned as {planned:?}"));
            }
            let told = table::told(&plan.engine).and_then(|c| table::loaded(&c)).map(of).map_err(|e| format!("{what}: the worker, {e}"))?;
            if told != want {
                return Err(format!("{what}: the worker is told {told:?}"));
            }
            Ok(plan.bytes)
        })
    });
    let wrong: Vec<_> = seen.iter().filter_map(|r| r.as_ref().err().map(String::as_str)).collect();
    assert!(wrong.is_empty(), "{} of {} loads:\n{}", wrong.len(), asked.len(), wrong.join("\n"));
    // the plan is one of the formats: smaller weights and smaller values take less of the card
    let bytes = |name, slots, ctx, named: Named| {
        let i = asked.iter().position(|a| (a.0, a.2, a.3, a.4) == (name, slots, ctx, named)).unwrap();
        *seen[i].as_ref().unwrap()
    };
    for name in ["q3", "q38", "q36", "glimmer", "gemma"] {
        for (slots, ctx) in [(1, 32_768), (4, 8192)] {
            let at = |named| bytes(name, slots, ctx, named);
            let small = if name == "gemma" { keys } else { plain[3] };
            assert_eq!(at(plain[0]), at(plain[1]), "{name}, {slots} x {ctx}: nothing named is BF16 named");
            assert!(at(plain[2]) < at(plain[1]) && at(small) < at(plain[2]), "{name}, {slots} x {ctx}: {:?}", [plain[1], plain[2], small].map(at));
        }
    }
}

/// The context told for a choice is one of these formats: a choice that a family does not run gets the reason
/// and no number, though the same load in other formats would fit.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn no_context_is_told_for_formats_that_a_load_refuses() {
    let site = site();
    let model = |name: &str| site.models.iter().find(|m| m.id == format!("formats-{name}-1")).unwrap();
    let of = |name: &str, kind| model(name).drafters.iter().find(|(k, _)| *k == kind).unwrap().1.clone();
    let bf16 = |drafter, fp8| Choice { parts: Default::default(), weights: Weights::Bf16, cache: Cache::Bf16, drafter, draft_fp8: fp8, head_fp8: false };
    for (name, kind) in [("q3", Kind::DSpine), ("q38", Kind::DSpine), ("gemma", Kind::DFlash2), ("q4", Kind::DFlash2)] {
        let (id, choice) = (&model(name).id, bf16(of(name, kind), Some(true)));
        let why = formats::refuse_unbuilt(&site.cfg, id, &choice).unwrap_err();
        assert!(why.contains("drafter"), "{name}: {why}");
        // the option stays named on the way to a load, which refuses it as well
        let next = formats::with(&site.cfg, id, &choice).unwrap();
        assert_eq!(next.per_model.iter().find(|(k, _)| k == id).unwrap().1.draft_fp8, Some(true), "{name}");
        assert!(formats::admit(&site.cfg, id, &choice, None).is_err(), "{name}");
        formats::refuse_unbuilt(&site.cfg, id, &bf16(of(name, kind), Some(false))).unwrap();
    }
    let values = Choice { cache: Cache::Bf16Fp8, ..bf16(Drafter::None, None) };
    assert!(formats::refuse_unbuilt(&site.cfg, &model("q38").id, &values).unwrap_err().contains("FP8 weights"));
    // the page's own request: a reason and no context for the FP8 drafter, a context for the BF16 one
    let id = &model("q3").id;
    let mut e = build_embed_harness(&[(id, false, None)], 4096, 64, 1, Vec::new(), None);
    let state = Arc::get_mut(&mut e.h.state).unwrap();
    (state.cfg.mock_engine, state.cfg.models, state.cfg.per_model) = (None, site.cfg.models.clone(), site.cfg.per_model.clone());
    let req = crate::server::http_io::HttpRequest {
        method: "POST".into(),
        target: "/gaudium/engine".into(),
        path: "/gaudium/engine".into(),
        query: Default::default(),
        headers: [("content-type", "application/json"), ("sec-fetch-site", "same-origin")].map(|(k, v)| (k.into(), v.into())).into(),
        body: Vec::new(),
        streamed: None,
    };
    let reply = |fp8| {
        let words = formats::json_of(&bf16(of("q3", Kind::DSpine), Some(fp8)));
        let asked = json::parse_json(&format!(r#"{{"action":"context_limits","id":"{id}","formats":{words}}}"#)).unwrap();
        let out = Arc::new(Mutex::new(Vec::new()));
        let mut conn = crate::server::conn::Conn::memory(Arc::clone(&out));
        let card = crate::engine::direct_hbm::TestFixture::from_cards(
            &[("01:00.0", 0, Some(crate::engine::direct_hbm::TEST_CARD_BYTES))], Ok(Some("/dev/accel/accel_controlD0".into())),
        );
        crate::engine::direct_hbm::with_test_probes(card, || {
            crate::server::registry::handle_in(&e.h.state, &req, true, &mut conn, "context_limits", &asked, &site.dir, &|| Ok(()));
        });
        let text = String::from_utf8(out.lock().unwrap().clone()).unwrap();
        text
    };
    let (yes, no) = (reply(false), reply(true));
    assert!(yes.starts_with("HTTP/1.1 200") && yes.contains(r#""fits":"#), "{yes}");
    assert!(no.starts_with("HTTP/1.1 400") && no.contains("FP8 only beside FP8 weights") && !no.contains(r#""fits":"#), "{no}");
}

/// The check ahead of the first calibration takes, without a table of scales, every load whose route is
/// planned with one: it refuses no start that would have worked. What the owner of a load refuses for its
/// lanes, context or drafter it refuses there, so nothing is measured for it.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_start_is_refused_before_scales_are_measured_only_where_its_route_is() {
    use crate::engine::direct_target::FAMILIES;
    let site = site();
    if crate::engine::fp8_pack::configured_act(&crate::engine::EngineConfig::new("none".into(), "none".into())).is_some() {
        return; // (this machine names a table for every load)
    }
    let families = ["q3", "q38", "q36", "q4", "glimmer", "gemma"];
    let none = Choice { parts: Default::default(), head_fp8: false, weights: Weights::Fp8, cache: Cache::Bf16, drafter: Drafter::None, draft_fp8: None };
    let mut asked = Vec::new();
    for name in families {
        let m = site.models.iter().find(|m| m.id == format!("formats-{name}-1")).unwrap();
        // (a plan of several Qwen4 lanes takes seconds, and one of a single lane needs the kernel files)
        let counts: &[u64] = if name == "q4" { &[2] } else { &[1, 4] };
        for &lanes in counts {
            asked.push((name, m, lanes, none.clone()));
            for (_, drafter) in &m.drafters {
                asked.push((name, m, lanes, Choice { drafter: drafter.clone(), draft_fp8: Some(true), ..none.clone() }));
            }
            if name != "q4" {
                asked.push((name, m, lanes, Choice { cache: Cache::Bf16Fp8, ..none.clone() }));
            }
        }
    }
    let judge = |(name, m, _, choice): &(&str, &Model, u64, Choice), lanes: u64, ctx: u64| -> Option<[Result<(), String>; 2]> {
        let [measured, pending] = [Some(site.dir.join(format!("{name}.scales"))), None].map(|table| {
            let id = format!("formats-{name}-scales");
            let mut cfg = formats::with(&site.cfg, &id, choice).ok()?;
            cfg.models.retain(|e| e.id == id);
            cfg.per_model.retain(|(k, _)| *k == id);
            let own = &mut cfg.per_model[0].1;
            (own.parallel, own.max_ctx, own.fp8_act) = (Some(lanes), Some(lanes * ctx), table.clone());
            let ids = [id.clone()];
            let owners = std::array::from_fn(|i| {
                (FAMILIES[i].family == m.family || (i == 0 && matches!(*name, "q3" | "q36")))
                    .then(|| direct::DirectAliases { ids: &ids, h6: site.dir.join("h6"), profile: None })
            });
            if let Err(e) = direct::prepare(&mut cfg, owners.each_ref().map(Option::as_ref)) {
                return Some(Err(e));
            }
            Some(match table {
                Some(_) => direct::routes_of(&cfg, owners, None, None, false).map(drop),
                None => {
                    let dir = site.dir.join(name);
                    let load = engine_config_of(&cfg, &id, &dir, served_max_ctx(&cfg, &id, &dir)).0;
                    assert!(crate::engine::first_scales::needed(&load), "{id}: nothing to measure");
                    // (the start plans everything before the first measurement, which is not run here)
                    let card = crate::engine::direct_hbm::TEST_CARD_BYTES;
                    match direct::measure_first_unpreflighted(&cfg, &owners, [None, None], &|_, _| Ok(Some(card)), &|_, _, _, _| Ok(())) {
                        // (every route was planned by then: the plan of the measurement itself reads the kernel files)
                        Err(e) if e.contains("first-load FP8 calibration: read ") => Ok(()),
                        done => done.map(drop),
                    }
                }
            })
        });
        measured.zip(pending).map(|(a, b)| [a, b])
    };
    let seen = formats::each(&asked, |a| (a.0, judge(a, a.2, 8192), format!("{} with {} lanes, {:?}", a.0, a.2, a.3)));
    for (_, got, what) in &seen {
        if let Some([Ok(()), Err(e)]) = got {
            panic!("{what}: a start that works was refused before its scales were measured: {e}");
        }
    }
    for name in families {
        let taken = seen.iter().filter(|(n, got, _)| *n == name && matches!(got, Some([Ok(()), Ok(())]))).count();
        assert!(taken > 0, "{name}: no load was taken by both: {:?}", seen.iter().filter(|s| s.0 == name).collect::<Vec<_>>());
    }
    let mut refused_ctx = 0usize;
    for a in asked.iter().filter(|a| a.3 == none && a.2 <= 2) {
        let [route, before] = judge(a, 65, 8192).unwrap();
        assert!(route.is_err() && before.is_err(), "{} with 65 lanes: a route {route:?}, before the scales {before:?}", a.0);
        // (a total that the server cannot divide into whole chunks is cut, not refused; single-lane
        // contexts are checked by each owner as its route checks them)
        let [route, before] = judge(a, 1, 5000).unwrap();
        assert_eq!(route.is_ok(), before.is_ok(), "{} at 5000 positions: a route {route:?}, before the scales {before:?}", a.0);
        refused_ctx += usize::from(route.is_err());
        // (several lanes whose total leaves less than one chunk a lane are refused before scales too)
        let [route, before] = judge(a, 2, 2000).unwrap();
        assert_eq!(route.is_ok(), before.is_ok(), "{} with 2 lanes of 2000: a route {route:?}, before the scales {before:?}", a.0);
    }
    assert!(refused_ctx >= 4, "expected single-lane non-chunk refusals, got {refused_ctx}");
}

#[test]
fn only_so_many_plans_are_made_at_once() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    let (gate, now, most) = (formats::Gate(Mutex::new(0), std::sync::Condvar::new()), AtomicUsize::new(0), AtomicUsize::new(0));
    formats::each(&[(); 40], |()| {
        let _place = gate.enter(3);
        most.fetch_max(now.fetch_add(1, SeqCst) + 1, SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(1));
        now.fetch_sub(1, SeqCst);
    });
    assert!((1..=3).contains(&most.load(SeqCst)));
    assert_eq!(*gate.0.lock().unwrap(), 0);
}

fn text<'a>(v: &'a JsonValue, path: &[&str]) -> &'a str {
    at(v, path).as_str().unwrap_or_else(|| panic!("no text at {path:?}"))
}

fn at<'a>(v: &'a JsonValue, path: &[&str]) -> &'a JsonValue {
    path.iter().fold(v, |v, k| match k.parse::<usize>() {
        Ok(i) => &v.as_array().unwrap()[i],
        Err(_) => v.get(k).unwrap_or_else(|| panic!("no field {k}")),
    })
}

/// The options of one part of a described screen: value and state, and the whole option of `want`.
fn options<'a>(screen: &'a JsonValue, part: &str) -> Vec<&'a JsonValue> {
    let parts = at(screen, &["parts"]).as_array().unwrap();
    let part = parts.iter().find(|p| text(p, &["key"]) == part).unwrap();
    at(part, &["options"]).as_array().unwrap().iter().collect()
}

fn option<'a>(screen: &'a JsonValue, part: &str, value: &str) -> &'a JsonValue {
    options(screen, part).into_iter().find(|o| text(o, &["value"]) == value).unwrap_or_else(|| panic!("{part} has no {value}"))
}

fn screen(cfg: &ServerConfig, id: &str, asked: &str) -> JsonValue {
    let v = json::parse_json(asked).unwrap();
    let card = Some(crate::engine::direct_hbm::TEST_CARD_BYTES);
    json::parse_json(&formats::describe_with_capacity(cfg, id, &v, &|_, _| Ok(card), &[]).unwrap()).unwrap()
}

/// The same parts and formats are on the screen of every model; what differs is the state of each, always
/// with a reason, and with a choice that a start takes where it can be picked.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn every_format_is_on_every_screen_with_a_choice_or_a_reason() {
    let site = site();
    // (Inkling 2 is planned from the headers of its weights, which no test has)
    let models: Vec<_> = site.models.iter().filter(|m| m.id.ends_with("-1") && m.family != ModelFamily::Inkling2).collect();
    let seen: std::collections::BTreeSet<String> = formats::each(&models, |m| {
        let id = m.id.replace("-1", "-scales");
        let s = screen(&site.cfg, &id, "{}");
        let fixed: Vec<Vec<&str>> = ["weights", "keys", "values", "draft", "head"].map(|p| options(&s, p).iter().map(|o| text(o, &["value"])).collect()).to_vec();
        for kind in Kind::ALL {
            assert!(options(&s, "drafter").iter().any(|o| text(o, &["label"]) == kind.label()), "{id} {}", kind.label());
        }
        for part in ["weights", "keys", "values", "drafter", "draft", "head"] {
            for o in options(&s, part) {
                match text(o, &["state"]) {
                    "ok" => {
                        let choice = formats::parse(at(o, &["formats"])).unwrap();
                        // (the screen planned it already)
                        let entry = text(o, &["entry"]);
                        assert_eq!(formats::judged(&formats::with(&site.cfg, entry, &choice).unwrap(), entry).unwrap().0, choice, "{id} {part}");
                    }
                    "later" | "never" => assert!(text(o, &["why"]).len() > 10, "{id} {part}: {}", text(o, &["value"])),
                    other => panic!("{other}"),
                }
            }
        }
        assert!(at(&s, &["plan", "bytes"]).as_u64().is_some_and(|n| n > 1 << 30), "{id}");
        format!("{fixed:?}")
    }).into_iter().collect();
    assert_eq!(seen.len(), 1, "{seen:?}");
}

/// The owner's case: Muse Glimmer with FP8 weights. Its keys are BF16 and FP8 is told as open work, its
/// values are chosen, its drafter goes or stays and has a format of its own.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn glimmer_offers_values_drafter_and_the_drafters_format() {
    let site = site();
    let id = "formats-glimmer-scales";
    let fp8 = option(&screen(&site.cfg, id, "{}"), "weights", "fp8").clone();
    let ask = |formats: &JsonValue| {
        let choice = formats::asked(&site.cfg, id, formats, &[]).unwrap();
        formats::refuse_unbuilt(&site.cfg, id, &choice).unwrap();
        screen(&site.cfg, id, &format!(r#"{{"formats":{}}}"#, formats::json_of(&formats::parse(formats).unwrap())))
    };
    let s = ask(at(&fp8, &["formats"]));
    // (the weights take no other part along)
    assert_eq!(["keys", "values", "drafter"].map(|k| text(&s, &["formats", k])), ["bf16", "bf16", "none"]);
    let s = ask(at(option(&s, "values", "fp8"), &["formats"]));
    assert_eq!(["weights", "keys", "values", "drafter"].map(|k| text(&s, &["formats", k])), ["fp8", "bf16", "fp8", "none"]);
    let state = |s: &JsonValue, part: &str, value: &str| text(option(s, part, value), &["state"]).to_string();
    assert_eq!(["bf16", "fp8"].map(|v| state(&s, "keys", v)), ["ok", "later"]);
    assert_eq!(["bf16", "fp8", "int4"].map(|v| state(&s, "values", v)), ["ok", "ok", "later"]);
    assert_eq!(["bf16", "fp8"].map(|v| state(&s, "draft", v)), ["never", "never"], "no drafter yet");
    assert_eq!(at(option(&s, "keys", "fp8"), &["issue"]).as_u64(), Some(447));
    let flash = options(&s, "drafter").into_iter().find(|o| text(o, &["label"]) == "DFlash2").unwrap();
    // (no name on this server drafts with it: it is found beside the checkpoint)
    assert!(text(flash, &["value"]).ends_with("glimmer-assistant") && text(flash, &["state"]) == "ok");
    let s = ask(at(flash, &["formats"]));
    assert_eq!(["bf16", "fp8"].map(|v| state(&s, "draft", v)), ["ok", "ok"]);
    assert_eq!(text(&s, &["formats", "draft"]), "bf16", "it does not follow the model");
    assert_eq!(text(&s, &["label"]), "FP8 weights, BF16 keys and FP8 values, DFlash2 in BF16");
    let s = ask(at(option(&s, "draft", "fp8"), &["formats"]));
    assert_eq!(["weights", "keys", "values", "draft"].map(|k| text(&s, &["formats", k])), ["fp8", "bf16", "fp8", "fp8"]);
    assert_eq!(text(&s, &["label"]), "FP8 weights, BF16 keys and FP8 values, DFlash2 in FP8");
    // a drafter from elsewhere is refused, also one that exists
    let other = site.dir.join("q38-dflash2");
    let v = json::parse_json(&format!(r#"{{"formats":{{"weights":"fp8","keys":"bf16","values":"fp8","drafter":"{}","draft":"bf16"}}}}"#, other.display())).unwrap();
    assert!(formats::describe_with_capacity(&site.cfg, id, &v, &|_, _| Ok(None), &[]).unwrap_err().contains("not one of this model's"));
}

/// When two aliases serve the same checkpoint on different-sized cards (FP8 on a smaller card,
/// BF16 on a larger card), the FP8 alias's `load_options` screen redirects the BF16 choice to the
/// BF16 alias and evaluates it against the BF16 alias's own card capacity, never the FP8 alias's;
/// if the redirected alias's card is missing, it fails closed without silent fallback.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn load_options_uses_redirected_alias_capacity_and_fails_closed_on_missing_card() {
    use crate::engine::direct_hbm::{limit_of, with_test_probes, TestFixture, SCAL_OVERHEAD, TEST_CARD_BYTES};
    use crate::engine::fp8_graph::WeightPrecision;
    use crate::engine::multi_card::pci::PciAddr;
    // Isolate `GAUDIUM_CARD_LAUNCH` in a child process so parallel tests never see it.
    if std::env::var_os("TEST_FORMATS_ALONE").is_none() {
        let out = gaudium_base::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "server::http_tests::formats_tests::load_options_uses_redirected_alias_capacity_and_fails_closed_on_missing_card",
                "--nocapture",
            ])
            .env("TEST_FORMATS_ALONE", "1")
            .env(crate::engine::multi_card::seat::LAUNCH, "card-launch --only {pci} --")
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        return;
    }
    let site = site();
    let dir = site.cfg.models.iter().find(|m| m.id == "formats-gemma-scales").unwrap().dir.clone();
    let fp8_act = site.cfg.per_model.iter().find(|(k, _)| k == "formats-gemma-scales").unwrap().1.fp8_act.clone();

    // Measure FP8 vs BF16 serving HBM for the same Gemma 4 31B checkpoint so we can pick a
    // smaller card strictly between the two. Keep only these two aliases in `cfg` so `names()`
    // exercises exact FP8 -> BF16 sibling redirection without other fixture aliases.
    let mut cfg = site.cfg.clone();
    cfg.models.clear();
    cfg.per_model.clear();
    cfg.models.push(ModelSpecEntry { id: "g4-fp8".into(), dir: dir.clone() });
    cfg.models.push(ModelSpecEntry { id: "g4-bf16".into(), dir: dir.clone() });
    cfg.per_model.push((
        "g4-fp8".into(),
        ModelRunOptions {
            max_ctx: Some(8192),
            parallel: Some(1),
            precision: Some(WeightPrecision::Fp8),
            fp8_act,
            cards: Some("02:00.0".into()),
            direct_family: Some(ModelFamily::Gemma4),
            ..Default::default()
        },
    ));
    cfg.per_model.push((
        "g4-bf16".into(),
        ModelRunOptions {
            max_ctx: Some(8192),
            parallel: Some(1),
            precision: Some(WeightPrecision::Bf16),
            cards: Some("01:00.0".into()),
            direct_family: Some(ModelFamily::Gemma4),
            ..Default::default()
        },
    ));

    let g4_ids = ["g4-fp8".to_string(), "g4-bf16".to_string()];
    let mut owners = direct::selection_snapshot().unwrap();
    owners.bind_added(&mut cfg, "g4-fp8", &dir).unwrap();
    owners.bind_added(&mut cfg, "g4-bf16", &dir).unwrap();
    let _scope = direct::scope_selection(&owners);
    let _ = g4_ids;

    let fp8_bytes = direct::plan(&mut cfg.clone(), "g4-fp8", None).unwrap().unwrap().bytes;
    let bf16_bytes = direct::plan(&mut cfg.clone(), "g4-bf16", None).unwrap().unwrap().bytes;
    assert!(
        bf16_bytes > fp8_bytes + (1 << 30),
        "expected BF16 ({bf16_bytes}) to exceed FP8 ({fp8_bytes})"
    );
    let small_card = fp8_bytes + (bf16_bytes - fp8_bytes) / 2 + SCAL_OVERHEAD;
    assert!(fp8_bytes < limit_of(small_card) && limit_of(small_card) < bf16_bytes);

    let fixture = TestFixture::from_cards(
        &[("01:00.0", 0, Some(TEST_CARD_BYTES)), ("02:00.0", 1, Some(small_card))],
        Err("this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL".into()),
    );
    with_test_probes(fixture, || {
        let empty = json::parse_json("{}").unwrap();
        let described = json::parse_json(&formats::describe(&cfg, "g4-fp8", &empty, &[]).unwrap()).unwrap();
        assert_eq!(at(&described, &["limit"]).as_u64(), Some(limit_of(small_card)));
        let bf16_opt = option(&described, "weights", "bf16");
        assert_eq!(
            text(bf16_opt, &["state"]),
            "ok",
            "BF16 option redirected to g4-bf16 on the larger card must not be rejected by g4-fp8's smaller card: {bf16_opt:?}"
        );
        assert_eq!(text(bf16_opt, &["entry"]), "g4-bf16");

        // Missing card on the redirected alias must fail closed on that option, never falling back
        // to the requested alias's card or `None`.
        let mut broken = cfg.clone();
        broken.per_model.iter_mut().find(|(k, _)| k == "g4-bf16").unwrap().1.cards = Some("09:00.0".into());
        let miss_pci = PciAddr::parse("09:00.0").unwrap().canonical();
        let described_broken = json::parse_json(&formats::describe(&broken, "g4-fp8", &empty, &[]).unwrap()).unwrap();
        let bad_opt = option(&described_broken, "weights", "bf16");
        assert_eq!(text(bad_opt, &["state"]), "never", "{bad_opt:?}");
        let why = text(bad_opt, &["why"]);
        assert!(
            why.contains("g4-bf16") && why.contains(&miss_pci) && why.contains("not found"),
            "redirected missing card must fail closed naming alias and PCI: {why}"
        );

        // Requesting the broken alias's own screen fails closed immediately.
        let own_err = formats::describe(&broken, "g4-bf16", &empty, &[]).unwrap_err();
        assert!(own_err.contains("g4-bf16") && own_err.contains(&miss_pci), "{own_err}");
    });
}

/// A choice is written as one line, applied at the next start to the options of the start and gone when the
/// start's own formats are chosen again. One that no longer loads is told and never swapped for another.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_choice_reaches_the_next_start_whole_or_not_at_all() {
    let site = site();
    let id = "formats-glimmer-scales";
    let base = site.dir.join("registry");
    fs::create_dir_all(&base).unwrap();
    fs::write(base.join("roots"), "").unwrap();
    let flash = Drafter::File(site.dir.join("glimmer-assistant"));
    let choice = Choice { parts: Default::default(), head_fp8: false, weights: Weights::Fp8, cache: Cache::Bf16, drafter: flash, draft_fp8: Some(false) };
    let (line, next) = formats::record(&site.cfg, id, &choice).unwrap();
    let line = line.unwrap();
    assert_eq!(formats::current(&next, id).unwrap().0, choice);
    let own = |cfg: &ServerConfig| format!("{:?}", cfg.per_model.iter().find(|(k, _)| k == id).unwrap().1);
    // trial and accepted alike, beside a context of the same model
    let lines = format!("{{\"context\":16384,\"id\":\"{id}\"}}\n{line}\n");
    for file in ["pending", "active"] {
        publish(&base, file, &lines).unwrap();
        let mut cfg = site.cfg.clone();
        assert_eq!(restore_from(&mut cfg, &base), Ok(file == "pending"));
        assert_eq!(formats::current(&cfg, id).unwrap().0, choice);
        assert!(formats::changed(&cfg, id) && own(&cfg).contains("max_ctx: Some(16384)"));
        // a later choice replaces it, and the start's own formats leave the start's own options
        let first = formats::current(&site.cfg, id).unwrap().0;
        let (line, back) = formats::record(&cfg, id, &first).unwrap();
        assert_eq!((line, own(&back)), (None, own(&site.cfg).replace("max_ctx: Some(8192)", "max_ctx: Some(16384)")));
    }
    // what a family does not run, or a drafter this server did not find, is refused with the reason
    let refused = |c: Choice| formats::record(&site.cfg, id, &c).map(|_| ()).unwrap_err();
    assert!(!refused(Choice { cache: Cache::Fp8, ..choice.clone() }).is_empty());
    let asked = |c: &Choice| formats::asked(&site.cfg, id, &json::parse_json(&formats::json_of(c)).unwrap(), &[]);
    assert_eq!(asked(&choice).unwrap(), choice);
    assert!(asked(&Choice { drafter: Drafter::File("/elsewhere".into()), ..choice.clone() }).unwrap_err().contains("drafters shown"));
    // the files of an accepted choice went away: the server starts, keeps the context and says so
    let gone = lines.replace("glimmer-assistant", "glimmer-gone");
    publish(&base, "active", &gone).unwrap();
    let mut cfg = site.cfg.clone();
    assert_eq!(restore_from(&mut cfg, &base), Ok(false));
    assert!(own(&cfg).contains("max_ctx: Some(16384)") && !formats::changed(&cfg, id));
    assert!(formats::catalog(&cfg, id).contains(r#""formatsLost":""#));
    // as a trial it ends the start, and the accepted lines come back at the next one
    publish(&base, "active", &lines).unwrap();
    publish(&base, "pending", &gone).unwrap();
    assert!(restore_from(&mut site.cfg.clone(), &base).is_err());
    let mut cfg = site.cfg.clone();
    assert_eq!(restore_from(&mut cfg, &base), Ok(false));
    assert_eq!(formats::current(&cfg, id).unwrap().0, choice);
}

/// What is new in the registry is loaded as chosen or ends the trial; what was accepted before and no longer
/// loads never stands in its way.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn an_accepted_line_that_no_longer_loads_does_not_end_a_trial() {
    let site = site();
    let id = "formats-glimmer-scales";
    let base = site.dir.join("registry-stale");
    fs::create_dir_all(&base).unwrap();
    fs::write(base.join("roots"), "").unwrap();
    let choice = Choice { parts: Default::default(), head_fp8: false, weights: Weights::Fp8, cache: Cache::Bf16, drafter: Drafter::None, draft_fp8: None };
    let good = formats::record(&site.cfg, id, &choice).unwrap().0.unwrap() + "\n";
    let gone = format!("{{\"formats\":{},\"id\":\"{id}\"}}\n", formats::json_of(&Choice { drafter: Drafter::File("/gone".into()), draft_fp8: Some(true), ..choice.clone() }));
    let context = |id: &str, n: u64| format!("{{\"context\":{n},\"id\":\"{id}\"}}\n");
    let start = |accepted: &str, new: &str| {
        publish(&base, "active", accepted).unwrap();
        publish(&base, "pending", &format!("{accepted}{new}")).unwrap();
        let mut cfg = site.cfg.clone();
        restore_from(&mut cfg, &base).map(|trial| {
            assert!(trial);
            (formats::current(&cfg, id).unwrap().0, crate::server::ctx_budget::CtxBudget::of(&cfg, id).per_slot().ok(), formats::are_lost(&cfg, id))
        })
    };
    let own = formats::current(&site.cfg, id).unwrap().0;
    // another model that left the command line, with a context and with formats
    for left in [context("left", 16_384), good.replace(id, "left")] {
        assert_eq!(start(&left, &good), Ok((choice.clone(), Some(8192), false)), "{left}");
    }
    // the same model: its drafter went away, and a new context comes
    assert_eq!(start(&gone, &context(id, 16_384)), Ok((own, Some(16_384), true)));
    // its accepted context is none any more, and new formats come
    assert_eq!(start(&context(id, 0), &good), Ok((choice, Some(8192), false)));
    // what is new and does not load ends the trial, whatever was accepted
    for (accepted, new) in [(String::new(), &gone), (context(id, 16_384), &gone), (good.clone(), &context(id, 0)), (gone.clone(), &context(id, 0))] {
        assert!(start(&accepted, new).is_err(), "{accepted}{new}");
    }
}

/// A DFusion file kept from other formats never keeps the model from loading in those chosen now, and it
/// says which ones it was made for.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn a_dfusion_file_of_other_formats_is_left_out_and_names_its_own() {
    use super::embed_http_tests::TempClean;
    use crate::dfusion::{Arguments, Origin, Runtime};
    use crate::server::fusion;
    let site = site();
    let id = "formats-glimmer-1";
    let base = site.dir.join("dfusion");
    fs::create_dir(&base).unwrap();
    let _cleanup = TempClean(vec![base.clone()]);
    let target = base.join("glimmer");
    let drafter = base.join("glimmer-assistant");
    fs::create_dir(&target).unwrap();
    fs::create_dir(&drafter).unwrap();
    fs::copy(site.dir.join("glimmer/config.json"), target.join("config.json")).unwrap();
    fs::write(target.join("tokenizer.json"), "{}").unwrap();
    fs::write(target.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    crate::engine::muse_glimmer::direct::draft_headers(&drafter);
    let layers = crate::engine::model_spec(&target).unwrap().n_layers;
    let original_config = site.dir.join("glimmer-assistant/config.json");
    let config = fs::read_to_string(&original_config).unwrap();
    fs::write(drafter.join("config.json"), config.replacen('{', &format!(r#"{{"num_target_layers": {layers},"#), 1)).unwrap();

    let mut cfg = site.cfg.clone();
    cfg.models.iter_mut().find(|m| m.id == id).unwrap().dir = target;
    let own = &mut cfg.per_model.iter_mut().find(|(k, _)| k == id).unwrap().1;
    own.draft_model = Some(drafter.clone());
    let file = base.join("kept.dfusion");
    let mut args = Arguments::default();
    args.set("--dfusion-file", file.to_str().unwrap().into()).unwrap();
    let options = args.finish().unwrap().unwrap();
    cfg.dfusion = Some(crate::dfusion::Options { model: Some(id.into()), ..options.clone() });
    let fit = |cfg: &ServerConfig| Runtime::fit(options.clone(), &direct::load_as_run(cfg, id).unwrap().unwrap().0).unwrap();

    let bf16 = Choice { parts: Default::default(), head_fp8: false, weights: Weights::Bf16, cache: Cache::Bf16, drafter: Drafter::File(drafter), draft_fp8: Some(false) };
    let set = |weights| formats::with(&cfg, id, &Choice { head_fp8: false, weights, ..bf16.clone() }).unwrap();
    let (stored, fp8) = (set(Weights::Lbf16), set(Weights::Fp8));
    assert!(formats::changed(&stored, id) && formats::changed(&fp8, id) && !formats::changed(&cfg, id));
    assert_eq!(fit(&cfg).file_name("coding"), "coding.bf16.dflash2.dfusion");
    assert_eq!(fit(&stored).file_name("coding"), "coding.bf16.dflash2.dfusion", "the same numbers");
    assert_eq!(fit(&fp8).file_name("coding"), "coding.fp8.dflash2.dfusion");

    let settled_on = |cfg: &ServerConfig, origin, managed| {
        let mut cfg = cfg.clone();
        cfg.dfusion.as_mut().unwrap().origin = origin;
        fusion::settle(&mut cfg, managed).map(|()| (fusion::selected(&cfg, id), fusion::off(&cfg, id).map(str::to_string)))
    };
    let settled = |cfg: &ServerConfig, origin| settled_on(cfg, origin, true);
    const ON: Result<(bool, Option<String>), String> = Ok((true, None));
    let saved = |cfg: &ServerConfig, asked: Option<&Choice>| {
        let text = crate::server::registry::heads_of(cfg, id, asked, &[], true, None).map(|h| h.json()).unwrap();
        json::parse_json(&text).unwrap().get("heads").unwrap().as_array().unwrap().to_vec()
    };
    // without a file every load may start one
    assert_eq!(settled(&fp8, Origin::Start), ON);
    fit(&cfg).save_new(&file);
    for same in [&cfg, &stored] {
        for origin in [Origin::Start, Origin::Kept, Origin::New] {
            assert_eq!(settled(same, origin), ON);
        }
    }
    let why = "This DFusion draft was made for BF16 weights, and the model is set to FP8 weights";
    for origin in [Origin::Start, Origin::Kept] {
        assert_eq!(settled(&fp8, origin), Ok((false, Some(why.into()))), "{origin:?}");
    }
    assert_eq!(settled(&fp8, Origin::New), Err(why.into()), "one chosen for this start is loaded as chosen or not at all");
    // widths meant for a seed that is left out end no start
    let mut widths = fp8.clone();
    (widths.draft_k, widths.dfusion.as_mut().unwrap().model) = (vec![15], Some(id.into()));
    assert!(check_draft_k_target(&widths).is_err());
    fusion::settle(&mut widths, true).unwrap();
    assert_eq!(check_draft_k_target(&widths), Ok(()));
    // a change that leaves the widths of `--draft-k` without a drafter is refused in words, before the restart
    let mut fixed = cfg.clone();
    (fixed.dfusion, fixed.draft_k) = (None, vec![7, 15]);
    let refused = crate::server::context::check_draft_k(&fixed).unwrap_err();
    // (another model that drafts with them keeps the change; `off` names no drafter)
    fixed.models.push(ModelSpecEntry { id: "plain".into(), dir: base.clone() });
    for (drafter, kept) in [("off", Err(refused.clone())), ("a-dspine", Ok(()))] {
        let own = ModelRunOptions { draft_model: Some(drafter.into()), ..Default::default() };
        fixed.per_model.retain(|(k, _)| k != "plain");
        fixed.per_model.push(("plain".into(), own));
        assert_eq!(crate::server::context::check_draft_k(&fixed), kept, "{drafter}");
    }
    assert!(refused.contains("--draft-k") && refused.contains("no other model drafts with it"), "{refused}");

    // the screen lists it with the formats to load instead, and it fits them
    let now = Choice { head_fp8: false, weights: Weights::Fp8, ..bf16.clone() };
    let rows = saved(&cfg, Some(&now));
    assert_eq!(rows.len(), 1);
    let said = |key: &str| rows[0].get(key).and_then(JsonValue::as_str).unwrap_or("");
    assert_eq!((said("name"), said("needs"), said("have"), said("entry"), said("why")), ("kept.dfusion", "BF16 weights", "FP8 weights", id, why));
    assert_eq!(rows[0].get("fits").and_then(JsonValue::as_bool), Some(false));
    let back = formats::parse(rows[0].get("formats").unwrap()).unwrap();
    assert_eq!(back, bf16);
    let rows = saved(&cfg, Some(&back));
    assert_eq!(rows[0].get("fits").and_then(JsonValue::as_bool), Some(true));
    assert!(matches!(rows[0].get("formats"), Some(JsonValue::Null)));

    // also from FP8 weights with the FP8 values that go with them and with no others
    let whole = Choice { cache: Cache::Bf16Fp8, draft_fp8: Some(true), ..now.clone() };
    let rows = saved(&formats::with(&cfg, id, &whole).unwrap(), None);
    let back = formats::parse(rows[0].get("formats").unwrap()).unwrap();
    assert_eq!((back.weights, back.cache.keys(), &back.drafter), (Weights::Bf16, "bf16", &bf16.drafter));
    // and another served name that runs them is offered instead
    let mut two = cfg.clone();
    let (entry, own) = (two.models.iter().find(|m| m.id == id).unwrap().dir.clone(), two.per_model.iter().find(|(k, _)| k == id).unwrap().1.clone());
    two.models.iter_mut().find(|m| m.id == "formats-glimmer-scales").unwrap().dir = entry;
    two.per_model.iter_mut().find(|(k, _)| k == "formats-glimmer-scales").unwrap().1 = own;
    let two = formats::with(&two, id, &whole).unwrap();
    // (the drafter format chosen for one model leaves the screens of the others as they were)
    for other in ["formats-glimmer-scales", "formats-glimmer-4", "formats-q38-1"] {
        assert_eq!(formats::current(&two, other), formats::current(&cfg, other).filter(|_| other != "formats-glimmer-scales").or(Some((bf16.clone(), Some(Kind::DFlash2)))), "{other}");
    }
    let rows = saved(&two, None);
    assert_eq!(rows[0].get("entry").and_then(JsonValue::as_str), Some("formats-glimmer-scales"));

    // a file made in formats of the screen does not keep the start's own from coming back; without a screen
    // the command line that names both is refused where the file is opened
    fs::remove_file(&file).unwrap();
    fit(&fp8).save_new(&file);
    assert!(settled(&cfg, Origin::Start).unwrap().1.unwrap().contains("made for FP8 weights"));
    assert_eq!(settled_on(&cfg, Origin::Start, false), ON);
    // once the server runs, the file chosen for its start is a kept one, and other formats can be chosen
    let mut running = cfg.clone();
    running.dfusion.as_mut().unwrap().origin = Origin::New;
    assert!(settled(&running, Origin::New).is_err());
    fusion::keep(&mut running);
    assert_eq!(running.dfusion.as_ref().unwrap().origin, Origin::Kept);

    // several cards take no file, whatever is in it
    let engine = direct::load_as_run(&fp8, id).unwrap().unwrap();
    assert_eq!(engine.1, 1);
    assert!(fusion::fit(options.clone(), &engine.0, 1).is_ok());
    assert!(fusion::fit(options.clone(), &engine.0, 2).err().unwrap().contains("one card"));

    // several lanes: a draft that trains alone is kept while no drafter is chosen, and is in the way of none
    let mut lanes = cfg.clone();
    let own = &mut lanes.per_model.iter_mut().find(|(k, _)| k == id).unwrap().1;
    (own.parallel, own.max_ctx, own.draft_model, own.draft_fp8) = (Some(4), Some(32768), None, None);
    fs::remove_file(&file).unwrap();
    fit(&lanes).save_new(&file);
    assert_eq!(settled(&lanes, Origin::Kept), ON);
    let drafted = formats::with(&lanes, id, &bf16).unwrap();
    assert_eq!(formats::current(&drafted, id), Some((bf16.clone(), Some(Kind::DFlash2))));
    assert!(settled(&drafted, Origin::Kept).unwrap().1.unwrap().contains("no DFusion seed beside it"));
    // an export for inference alone runs on one lane; on several it is left out as well
    fs::remove_file(&file).unwrap();
    fit(&lanes).save_export(&file);
    assert!(settled(&lanes, Origin::Kept).unwrap().1.unwrap().contains("resumable seed"));
    let mut one = lanes.clone();
    one.per_model.iter_mut().find(|(k, _)| k == id).unwrap().1.parallel = Some(1);
    assert_eq!(settled(&one, Origin::Kept), ON);

    // a damaged file is left out too
    fs::write(&file, "damaged").unwrap();
    assert!(!settled(&cfg, Origin::Kept).unwrap().0);
    assert!(saved(&cfg, None).is_empty());
    assert_eq!(fs::read_to_string(original_config).unwrap(), config);
}

/// A registry line from a server with configurable output layers must never
/// silently become a BF16 readout on a server with fewer choices.
#[test]
fn explicit_registry_heads_are_preserved_or_refused() {
    let base = r#"{"weights":"fp8","keys":"bf16","values":"bf16","drafter":"none"}"#;
    let parse = |s: &str| formats::parse(&json::parse_json(s).unwrap());
    assert!(parse(base).is_ok());
    for head in ["bf16", "fp8", "fp8-amax"] {
        let line = base.replace('}', &format!(r#","head":"{head}"}}"#));
        match parse(&line) {
            Ok(choice) => {
                let saved = json::parse_json(&formats::json_of(&choice)).unwrap();
                assert_eq!(saved.get("head").and_then(JsonValue::as_str).unwrap_or("bf16"), head);
            }
            Err(why) => assert!(head != "bf16" && why.contains("output layer"), "{why}"),
        }
    }
}

/// A name whose own formats were changed still lends the scales it was started with.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn the_scales_of_a_name_that_runs_bf16_now_are_still_found() {
    let site = site();
    let plain = Choice { parts: Default::default(), head_fp8: false, weights: Weights::Bf16, cache: Cache::Bf16, drafter: Drafter::None, draft_fp8: None };
    let (line, cfg) = formats::record(&site.cfg, "formats-q38-scales", &plain).unwrap();
    assert!(line.is_some());
    for id in ["formats-q38-1", "formats-q38-4"] {
        let next = formats::with(&cfg, id, &Choice { head_fp8: false, weights: Weights::Fp8, ..plain.clone() }).unwrap();
        assert_eq!(formats::judged(&next, id).unwrap().0.weights, Weights::Fp8, "{id}");
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn holo4_aliases_plan_native_context_and_separate_formats() {
    use crate::engine::qwen3;
    let site = site();
    for name in ["q38", "q36"] {
        let dir = site.dir.join(name);
        let mut sizes = Vec::new();
        for (alias, weights) in [("1", Weights::Bf16), ("scales", Weights::Fp8)] {
            let id = format!("formats-{name}-{alias}");
            let (mut cfg, _) = engine_config_of(&site.cfg, &id, &dir, 262144);
            cfg.vision_max_patches = 4096;
            cfg.vision_max_tokens = 1024;
            cfg.prefix_slots = 1;
            let loaded = table::loaded(&cfg).unwrap();
            assert_eq!((loaded.weights, loaded.drafter), (weights, None));
            let bytes = qwen3::direct::serving_bytes(&cfg, false).unwrap();
            eprintln!("{id} at {} positions with vision: {bytes} bytes", cfg.max_ctx);
            sizes.push(bytes);
            use crate::engine::lm_head::LmHeadPrecision;
            cfg.lm_head = LmHeadPrecision::Fp8;
            if weights == Weights::Fp8 {
                assert!(table::loaded(&cfg).unwrap().head_fp8);
                let smaller = qwen3::direct::serving_bytes(&cfg, false).unwrap();
                eprintln!("{id} FP8 head at {} positions with vision: {smaller} bytes", cfg.max_ctx);
                assert!(smaller < bytes);
                let first = formats::current(&site.cfg, &id).unwrap().0;
                let head = Choice { head_fp8: true, ..first.clone() };
                let (_, next) = formats::record(&site.cfg, &id, &head).unwrap();
                assert_eq!(formats::current(&next, &id).unwrap().0, head);
                assert_eq!(formats::parse(&json::parse_json(&formats::json_of(&head)).unwrap()).unwrap(), head);
                assert_eq!(formats::record(&next, &id, &first).unwrap().0, None);
            } else {
                assert!(table::loaded(&cfg).is_err());
            }
            cfg.lm_head = LmHeadPrecision::Fp8Amax;
            assert!(table::loaded(&cfg).is_err());
        }
        assert!(sizes[0] > sizes[1] && sizes[1] > 1 << 30);
    }
}

#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn holo4_calibration_follows_the_checkpoint_across_lane_counts() {
    use crate::engine::{fp8_graph::WeightPrecision, fp8_pack};
    let site = site();
    for name in ["q38", "q36"] {
        let dir = site.dir.join(format!("{name}-tagged"));
        fs::create_dir(&dir).unwrap();
        fs::copy(site.dir.join(name).join("config.json"), dir.join("config.json")).unwrap();
        let shard = dir.join("model.safetensors");
        fs::write(&shard, b"\x02\0\0\0\0\0\0\0{}a").unwrap();
        let path = dir.join("act.txt");
        let (scales, kept) = crate::fp8::load_act_sites(&site.dir.join(format!("{name}.scales"))).unwrap();
        let source = fp8_pack::Q3Source::of(&dir).unwrap();
        source.store(&dir, &path, &scales, &kept, "token ids").unwrap();
        let (mut cfg, _) = engine_config_of(&site.cfg, &format!("formats-{name}-scales"), &dir, 8192);
        cfg.fp8_act = Some(path.clone());
        for lanes in [1, 4] {
            cfg.lanes = lanes;
            assert_eq!(table::loaded(&cfg).unwrap().weights, Weights::Fp8);
        }

        // Same model geometry, different weights. Neither admission path may silently switch to BF16.
        fs::write(&shard, b"\x02\0\0\0\0\0\0\0{}b").unwrap();
        assert!(source.store(&dir, &path, &scales, &kept, "token ids").is_err());
        for lanes in [1, 4] {
            cfg.lanes = lanes;
            assert!(table::loaded(&cfg).unwrap_err().contains("different checkpoint"));
        }
        cfg.precision = WeightPrecision::Bf16;
        assert_eq!(table::loaded(&cfg).unwrap().weights, Weights::Bf16);
    }
}

/// Regression test for #1694: when a Muse Glimmer DFlash2 checkpoint folder is named
/// `*-assistant` and `registry::BASE` holds pre-`prepare` options (`direct_family == None`),
/// switching from the FP8 alias (`bf16-fp8` cache + FP8 DFlash2) to the BF16 alias keeps DFlash2
/// across `load_options`, `context_limits`, and `set_formats` instead of misclassifying the
/// drafter as MTP ("This model's file has no MTP head.") or dropping default card vision.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn glimmer_assistant_dflash2_switches_from_fp8_to_bf16_on_model_screen() {
    use super::embed_http_tests::TempClean;
    use crate::engine::{
        direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES},
        fp8_graph::WeightPrecision,
    };
    // Isolate `set_formats`'s process-wide `signals::term_flag()` in a child process so sibling
    // server tests never observe a restart signal mid-request, clearing `GAUDIUM_CARDS` and
    // ambient drafter env vars so host settings never alter the test's single fake card or options.
    if std::env::var_os("TEST_FORMATS_1694_ALONE").is_none() {
        let mut cmd = gaudium_base::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "server::http_tests::formats_tests::glimmer_assistant_dflash2_switches_from_fp8_to_bf16_on_model_screen",
            "--nocapture",
        ])
        .env("TEST_FORMATS_1694_ALONE", "1")
        .env_remove("GAUDIUM_CARDS");
        for &var in crate::engine::step_opts::DRAFTER_ENV_VARS {
            cmd.env_remove(var);
        }
        let out = cmd.output().unwrap();
        assert!(out.status.success(), "{out:?}");
        return;
    }
    let site = site();
    let work = site.dir.join("glimmer-1694");
    fs::create_dir_all(&work).unwrap();
    let _cleanup = TempClean(vec![work.clone()]);
    let model_dir = work.join("Muse-Glimmer-1.5-30B");
    let draft_dir = work.join("Muse-Glimmer-1.5-30B-assistant");
    let reg = work.join("registry");
    fs::create_dir_all(&model_dir).unwrap();
    fs::create_dir_all(&draft_dir).unwrap();
    fs::create_dir_all(&reg).unwrap();
    fs::write(reg.join("roots"), "").unwrap();
    publish(&reg, "active", "").unwrap();

    fs::write(model_dir.join("config.json"), crate::engine::muse_glimmer::tests::glimmer_15_config()).unwrap();
    fs::copy(site.dir.join("glimmer-assistant/config.json"), draft_dir.join("config.json")).unwrap();
    crate::engine::muse_glimmer::direct::draft_headers(&draft_dir);

    let mut e = build_embed_harness(
        &[("Muse-Glimmer-1.5-30B-FP8", false, None), ("Muse-Glimmer-1.5-30B", false, None)],
        1_048_576,
        64,
        1,
        Vec::new(),
        None,
    );
    let (_, fp8_values) = crate::core::kv_cache::parse_kv_cache("bf16-fp8").unwrap();
    {
        let state = Arc::get_mut(&mut e.h.state).unwrap();
        state.cfg.mock_engine = None;
        state.cfg.vision = true;
        if let Some(kernels) = std::env::var_os("GAUDIUM_KERNELS") {
            state.cfg.kernels_dir = kernels.into();
        }
        state.cfg.models = vec![
            ModelSpecEntry { id: "Muse-Glimmer-1.5-30B-FP8".into(), dir: model_dir.clone() },
            ModelSpecEntry { id: "Muse-Glimmer-1.5-30B".into(), dir: model_dir.clone() },
        ];
        // Pre-`direct::prepare` state (`direct_family: None`), matching `registry::BASE`.
        state.cfg.per_model = vec![
            (
                "Muse-Glimmer-1.5-30B-FP8".into(),
                ModelRunOptions {
                    max_ctx: Some(1_048_576),
                    parallel: Some(1),
                    precision: Some(WeightPrecision::Fp8),
                    kv_dtype: Some(crate::decisions::KvDtype::KvBf16),
                    kv_fp8_values: fp8_values,
                    draft_model: Some(draft_dir.clone()),
                    draft_fp8: Some(true),
                    direct_family: None,
                    ..Default::default()
                },
            ),
            (
                "Muse-Glimmer-1.5-30B".into(),
                ModelRunOptions {
                    max_ctx: Some(1_048_576),
                    parallel: Some(1),
                    precision: Some(WeightPrecision::Bf16),
                    draft_model: Some(draft_dir.clone()),
                    direct_family: None,
                    ..Default::default()
                },
            ),
        ];
        state.models[0].dir = model_dir.clone();
        state.models[1].dir = model_dir.clone();
    }

    let mut owners = direct::selection_snapshot().unwrap();
    let mut bind_cfg = e.h.state.cfg.clone();
    owners.bind_added(&mut bind_cfg, "Muse-Glimmer-1.5-30B-FP8", &model_dir).unwrap();
    owners.bind_added(&mut bind_cfg, "Muse-Glimmer-1.5-30B", &model_dir).unwrap();
    assert!(e.h.state.cfg.per_model.iter().all(|(_, o)| o.direct_family.is_none()));
    let _scope = direct::scope_selection(&owners);
    let state = &e.h.state;

    let req = crate::server::http_io::HttpRequest {
        method: "POST".into(),
        target: "/gaudium/engine".into(),
        path: "/gaudium/engine".into(),
        query: HashMap::new(),
        headers: [("content-type", "application/json"), ("sec-fetch-site", "same-origin")]
            .map(|(k, v)| (k.into(), v.into()))
            .into(),
        body: Vec::new(),
        streamed: None,
    };
    let ask = |action: &str, id: &str, more: &str| {
        crate::signals::term_flag().store(false, std::sync::atomic::Ordering::Release);
        let body = json::parse_json(&format!(r#"{{"action":"{action}","id":"{id}"{more}}}"#)).unwrap();
        let out = Arc::new(Mutex::new(Vec::new()));
        let mut conn = crate::server::conn::Conn::memory(Arc::clone(&out));
        let cards = TestFixture::from_cards(
            &[("01:00.0", 0, Some(TEST_CARD_BYTES))],
            Ok(Some("/dev/accel/accel_controlD0".into())),
        );
        with_test_probes(cards, || {
            crate::server::registry::handle_in(&state, &req, true, &mut conn, action, &body, &reg, &|| Ok(()));
        });
        let resp = String::from_utf8(out.lock().unwrap().clone()).unwrap();
        let (head, payload) = resp.split_once("\r\n\r\n").unwrap();
        (head.starts_with("HTTP/1.1 200"), payload.to_string())
    };

    // 1. Open `load_options` on the FP8 alias and inspect clicking BF16 weights.
    let (ok, fp8_body) = ask("load_options", "Muse-Glimmer-1.5-30B-FP8", "");
    assert!(ok, "{fp8_body}");
    let fp8_view = json::parse_json(&fp8_body).unwrap();
    assert_eq!(text(&fp8_view, &["vision", "start"]), "on", "{fp8_body}");
    let bf16_opt = option(&fp8_view, "weights", "bf16");
    assert_eq!(text(bf16_opt, &["state"]), "ok", "{bf16_opt:?}");
    assert_eq!(text(bf16_opt, &["entry"]), "Muse-Glimmer-1.5-30B");
    let also: Vec<_> = at(bf16_opt, &["also"])
        .as_array()
        .unwrap()
        .iter()
        .filter_map(JsonValue::as_str)
        .collect();
    assert_eq!(also, ["values BF16"]);
    let bf16_formats = formats::json_of(&formats::parse(at(bf16_opt, &["formats"])).unwrap());

    // 2. Query both `load_options` and `context_limits` on the redirected BF16 alias with the
    //    clicked `formats` payload (exact sequence triggered by `pickFormat` in `ui/js/ui/setup.js`).
    let more = format!(r#","formats":{bf16_formats}"#);
    let (ok, bf16_body) = ask("load_options", "Muse-Glimmer-1.5-30B", &more);
    assert!(ok, "load_options rejected BF16 + -assistant DFlash2: {bf16_body}");
    let bf16_view = json::parse_json(&bf16_body).unwrap();
    assert_eq!(
        ["weights", "keys", "values", "draft"].map(|k| text(&bf16_view, &["formats", k])),
        ["bf16", "bf16", "bf16", "fp8"],
    );
    assert_eq!(text(&bf16_view, &["label"]), "BF16 weights, BF16 cache, DFlash2 in FP8");
    assert_eq!(text(&bf16_view, &["vision", "start"]), "on", "{bf16_body}");
    assert!(at(&bf16_view, &["plan", "bytes"]).as_u64().unwrap() > 1 << 30, "{bf16_body}");

    let (ok, limits_body) = ask("context_limits", "Muse-Glimmer-1.5-30B", &more);
    assert!(ok, "context_limits rejected BF16 + -assistant DFlash2: {limits_body}");
    let limits = json::parse_json(&limits_body).unwrap();
    assert_eq!(at(&limits, &["model"]).as_u64(), Some(1_048_576), "{limits_body}");

    // 3. Persist via `set_formats` and verify registry reload keeps BF16 weights + DFlash2.
    let (ok, save_body) = ask("set_formats", "Muse-Glimmer-1.5-30B", &more);
    assert!(ok, "set_formats rejected BF16 + -assistant DFlash2: {save_body}");
    let mut reloaded = state.cfg.clone();
    assert_eq!(restore_from(&mut reloaded, &reg), Ok(true));
    let (resolved, kind) = formats::current(&reloaded, "Muse-Glimmer-1.5-30B").unwrap();
    assert_eq!(
        (resolved.weights, resolved.cache, kind, resolved.draft_fp8),
        (Weights::Bf16, Cache::Bf16, Some(Kind::DFlash2), Some(true)),
    );
    crate::signals::term_flag().store(false, std::sync::atomic::Ordering::Release);
}

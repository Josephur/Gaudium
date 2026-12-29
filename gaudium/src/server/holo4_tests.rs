//! Holo4's two Qwen exports. Generate the common metadata, never ship a checkpoint or
//! its prompt. Set HOLO4_METADATA to a directory containing Holo4-27B and Holo4-35B-A3B
//! to exercise the published tokenizer, templates and complete indices as well.
use super::*;
use super::routes::cases::check_prefix_reporting;
use super::sampling::cases::{check_cancel_and_recovery, check_lane_logprobs, check_lane_sampling};
use crate::engine::{self, qwen3, LaunchCheck};
use crate::vision::{test_util, VisionSpec};

pub(super) fn config(moe: bool) -> String {
    let (arch, kind, hidden, layers, heads, kv, values, extra, mlp) = if moe {
        (
            "Qwen3_5Moe",
            "qwen3_5_moe",
            2048,
            40,
            16,
            2,
            32,
            "",
            r#""num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,
            "shared_expert_intermediate_size":512,"output_router_logits":false"#,
        )
    } else {
        (
            "Qwen3_5",
            "qwen3_5",
            5120,
            64,
            24,
            4,
            48,
            r#""language_model_only":false,"#,
            r#""intermediate_size":17408,"output_gate_type":"swish""#,
        )
    };
    let types = [r#""linear_attention","linear_attention","linear_attention","full_attention""#]
        .repeat(layers / 4)
        .join(",");
    format!(
        r#"{{
        "architectures":["{arch}ForConditionalGeneration"],"dtype":"bfloat16",{extra}
        "model_type":"{kind}","tie_word_embeddings":false,"transformers_version":"5.6.2",
        "image_token_id":248056,"video_token_id":248057,"vision_start_token_id":248053,"vision_end_token_id":248054,
        "text_config":{{
            "model_type":"{kind}_text","hidden_size":{hidden},"num_hidden_layers":{layers},{mlp},
            "num_attention_heads":{heads},"num_key_value_heads":{kv},"head_dim":256,
            "layer_types":[{types}],"full_attention_interval":4,"linear_conv_kernel_dim":4,
            "linear_num_key_heads":16,"linear_num_value_heads":{values},"linear_key_head_dim":128,"linear_value_head_dim":128,
            "max_position_embeddings":262144,"mtp_num_hidden_layers":1,"mtp_use_dedicated_embeddings":false,
            "attention_bias":false,"attention_dropout":0.0,"attn_output_gate":true,
            "dtype":"bfloat16","hidden_act":"silu","initializer_range":0.02,"mamba_ssm_dtype":"float32",
            "bos_token_id":248044,"eos_token_id":248044,"pad_token_id":null,"vocab_size":248320,
            "tie_word_embeddings":false,"use_cache":true,"router_aux_loss_coef":0.001,"rms_norm_eps":1e-6,
            "partial_rotary_factor":0.25,"rope_parameters":{{"mrope_interleaved":true,"mrope_section":[11,11,10],
                "partial_rotary_factor":0.25,"rope_theta":10000000,"rope_type":"default"}}
        }},
        "vision_config":{{
            "model_type":"{kind}_vision","out_hidden_size":{hidden},"dtype":"bfloat16","deepstack_visual_indexes":[],
            "depth":27,"hidden_act":"gelu_pytorch_tanh","hidden_size":1152,"in_channels":3,"initializer_range":0.02,
            "intermediate_size":4304,"num_heads":16,"num_position_embeddings":2304,"patch_size":16,
            "spatial_merge_size":2,"temporal_patch_size":2
        }}
    }}"#
    )
}

fn check_export(dir: &Path, moe: bool) {
    let text = ModelText::open(dir).unwrap();
    let spec = text.spec().unwrap();
    spec.validate().unwrap();
    assert_eq!(
        spec.family,
        if moe {
            ModelFamily::Qwen35Moe
        } else {
            ModelFamily::Qwen35Dense
        }
    );
    assert_eq!(spec.text_prefix, "model.language_model.");
    assert!(!spec.fp8_quantized && spec.has_vision && !text.uses_qwen4_protocol());
    assert_eq!(text.max_positions(), Some(262144));
    assert_eq!(text.generation_eos_ids(), [248046, 248044]);
    assert_eq!(
        (spec.n_linear_layers(), spec.n_full_attention_layers()),
        if moe { (30, 10) } else { (48, 16) }
    );
    assert_eq!(
        (spec.n_experts, spec.experts_per_tok),
        if moe { (256, 8) } else { (0, 0) }
    );
    let vs = VisionSpec::from_model_dir(dir).unwrap();
    assert_eq!(
        (vs.depth, vs.hidden, vs.n_heads, vs.intermediate),
        (27, 1152, 16, 4304)
    );
    assert_eq!(
        (vs.patch_row(), vs.patches_per_token(), vs.pos_side()),
        (1536, 4, 48)
    );
    assert_eq!(vs.out_hidden, spec.hidden);
    assert!(vs.video.is_some() && vs.deepstack.is_empty() && vs.gelu_tanh);
    assert_eq!(
        (
            vs.vision_start_id,
            vs.vision_end_id,
            vs.image_token_id,
            vs.video_token_id
        ),
        (248053, 248054, 248056, 248057)
    );
    assert_eq!(vs.mrope_section, [11, 11, 10]);
    let taps = qwen3::tap_model(&spec, spec.kv_dtype);
    assert_eq!(
        taps.attention_units,
        (3..spec.n_layers).step_by(4).collect::<Vec<_>>()
    );
    assert!(taps
        .attention_units
        .contains(&taps.default_radar_unit.unwrap()));
    assert_eq!((taps.hidden, taps.units), (spec.hidden, spec.n_layers));
    for lanes in [1, 4] {
        assert!(engine::applies_penalties(spec.family, lanes));
        assert!(engine::has_logprob_readout(spec.family, lanes));
        assert!(engine::spec_off_per_request(spec.family, lanes, false));
    }
    assert!(!formats::has_mtp_head(dir, spec.family));
    let mut cfg = Qwen3Config::new(dir.into(), PathBuf::new());
    assert!(engine::launch_check(&cfg, None).unwrap().is_none());
    cfg.spec = Some(qwen3::spec::SpecConfig {
        method: planned_method("mtp", None).unwrap(),
        draft_k: vec![4],
    });
    assert!(
        matches!(engine::launch_check(&cfg, None).unwrap(), Some(LaunchCheck::Refused(why)) if why.contains("mtp.fc.weight"))
    );
}

#[test]
fn exported_targets_with_an_inherited_layer_count_need_no_mtp_shards() {
    let dir = std::env::temp_dir().join(format!("gaudium-holo4-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    for (name, data) in [
        (
            "preprocessor_config.json",
            test_util::QWEN38_27B_PREPROCESSOR,
        ),
        (
            "video_preprocessor_config.json",
            test_util::QWEN38_27B_VIDEO_PREPROCESSOR,
        ),
        (
            "generation_config.json",
            r#"{"bos_token_id":248044,"do_sample":true,"eos_token_id":[248046,248044],
            "pad_token_id":248044,"temperature":1.0,"top_k":20,"top_p":0.95,"transformers_version":"5.6.2"}"#,
        ),
    ] {
        fs::write(dir.join(name), data).unwrap();
    }
    for moe in [false, true] {
        fs::write(dir.join("config.json"), config(moe)).unwrap();
        let (shards, mlp) = if moe {
            (26, "experts.gate_up_proj")
        } else {
            (18, "gate_proj.weight")
        };
        let index = format!(
            r#"{{"weight_map":{{
            "model.language_model.layers.0.mlp.{mlp}":"model-00001-of-{shards:05}.safetensors",
            "model.visual.merger.linear_fc2.weight":"model-00001-of-{shards:05}.safetensors",
            "lm_head.weight":"model-{shards:05}-of-{shards:05}.safetensors"
        }}}}"#
        );
        fs::write(dir.join("model.safetensors.index.json"), index).unwrap();
        check_export(&dir, moe);
    }
    fs::remove_file(dir.join("model.safetensors.index.json")).unwrap();
    fs::write(
        dir.join("model.safetensors"),
        [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}'],
    )
    .unwrap();
    assert!(qwen3::open_weights(&dir, None, false).is_ok());
    let sc = qwen3::spec::SpecConfig {
        method: planned_method("mtp", None).unwrap(),
        draft_k: vec![1],
    };
    assert!(qwen3::open_weights(&dir, Some(&sc), false)
        .err()
        .unwrap()
        .contains("mtp.fc.weight"));
    assert!(qwen3::spec::mtp::check_head(|_| true).is_ok());
    assert!(qwen3::spec::mtp::check_head(|k| k != "mtp.layers.0.self_attn.v_proj.weight").is_err());
    fs::remove_dir_all(dir).unwrap();
}

/// The index can arrive before the weights, or outlive a replaced shard. The
/// format screen, per-alias admission and actual file reader must agree.
#[test]
fn indexed_mtp_requires_the_head_shards_for_both_exports() {
    let dir = std::env::temp_dir().join(format!("gaudium-holo4-mtp-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let mut cfg = harness().state.cfg.clone();
    cfg.models.clear();
    cfg.per_model.clear();
    for (id, own_mtp) in [("target", false), ("draft", true)] {
        cfg.models.push(ModelSpecEntry { id: id.into(), dir: dir.clone() });
        cfg.per_model.push((id.into(), ModelRunOptions { own_mtp, ..Default::default() }));
    }

    // Synthetic headers only. The packer checks shapes and numerical types later.
    let names = std::cell::RefCell::new(Vec::new());
    qwen3::spec::mtp::check_head(|name| {
        names.borrow_mut().push(name.to_owned());
        true
    }).unwrap();
    let names = names.into_inner();
    let index = names.iter().map(|name| format!(r#""{name}":"head.safetensors""#)).collect::<Vec<_>>().join(",");
    let write_head = |keys: &[String]| {
        let rows = keys.iter().enumerate().map(|(i, name)| {
            format!(r#""{name}":{{"dtype":"BF16","shape":[1],"data_offsets":[{},{}]}}"#, 2 * i, 2 * i + 2)
        }).collect::<Vec<_>>().join(",");
        let header = format!("{{{rows}}}");
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + 2 * keys.len(), 0);
        fs::write(dir.join("head.safetensors"), bytes).unwrap();
    };
    for moe in [false, true] {
        fs::write(dir.join("config.json"), config(moe)).unwrap();
        let family = engine::model_spec(&dir).unwrap().family;
        let (draft, _) = engine_config_of(&cfg, "draft", &dir, 8192);
        assert!(draft.spec.is_some());
        let check = |present: bool| {
            assert_eq!(qwen3::open_weights(&dir, draft.spec.as_ref(), false).is_ok(), present);
            assert_eq!(formats::has_mtp_head(&dir, family), present, "{family:?}");
            let refused = launch_checks(&cfg, None, None, || Ok(())).unwrap();
            assert_eq!(refused.contains_key("draft"), !present, "{family:?}: {refused:?}");
            assert!(!refused.contains_key("target"));
        };
        let shard = dir.join("head.safetensors");
        let _ = fs::remove_file(&shard);
        let map = dir.join("model.safetensors.index.json");
        let _ = fs::remove_file(&map);
        check(false);
        fs::write(&map, format!(r#"{{"weight_map":{{{index}}}}}"#)).unwrap();
        check(false);
        write_head(&names[1..]);
        check(false);
        assert!(qwen3::open_weights(&dir, None, false).is_ok());
        write_head(&names);
        check(true);
    }
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn sampling_prefix_usage_and_cancellation_follow_the_shared_http_contract() {
    for moe in [false, true] {
        let spec = ModelSpec::from_config_json(&config(moe)).unwrap();
        let with_spec = |mut h: Harness| {
            Arc::get_mut(&mut h.state).unwrap().models[0].spec = spec.clone();
            h
        };
        check_prefix_reporting(with_spec(harness()));
        check_cancel_and_recovery(with_spec(harness()));
        for lanes in [1, 3] {
            check_lane_logprobs(with_spec(lane_harness_family(lanes, spec.family)));
            check_lane_sampling(with_spec(lane_harness_family(lanes, spec.family)));
        }
    }
}

/// A screenshot after an action is a tool result. Keep its place in the conversation
/// and return typed coordinates even when the function arrives in streaming fragments.
fn computer_turn(moe: bool, template: ChatTemplate) {
    let mut h = vision_harness(4096, 4096);
    let model = &mut Arc::get_mut(&mut h.state).unwrap().models[0];
    model.spec = ModelSpec::from_config_json(&config(moe)).unwrap();
    model.format = template.format.clone();
    model.chat = Some(template);
    let vs = &mut model.vision.as_mut().unwrap().spec;
    vs.out_hidden = model.spec.hidden;
    let request = r#"{"messages":[{"role":"user","content":"Select a file."},
        {"role":"assistant","tool_calls":[{"id":"one","type":"function","function":{"name":"computer","arguments":"{\"action\":\"screenshot\"}"}}]},
        {"role":"tool","tool_call_id":"one","content":[{"type":"image_url","image_url":{"url":"IMAGE"}}]}],
        "stream":true,"seed":31,"temperature":0.25,
        "tools":[{"type":"function","function":{"name":"computer","parameters":{"type":"object",
        "properties":{"action":{"type":"string"},"coordinate":{"type":"array","items":{"type":"integer"}}}}}}]}"#;
    h.script("Found it.</think>\n\n<tool_call>\n<function=computer>\n<parameter=action>\nclick\n</parameter>\n<parameter=coordinate>\n[17,42]\n</parameter>\n</function>\n</tool_call>");
    let (status, body) = h.post(
        "/v1/chat/completions",
        &request.replace("IMAGE", &image_url(256, 256, 1)),
    );
    assert_eq!(status, 200, "{body}");
    let reply = collect_chat_stream(&body);
    assert!(reply.done && reply.finish == "tool_calls", "{body}");
    assert_eq!(reply.reasoning, "Found it.");
    assert_eq!(reply.calls.len(), 1);
    assert_eq!(reply.calls[0].1, "computer");
    assert_eq!(
        reply.calls[0].2,
        r#"{"action":"click","coordinate":[17,42]}"#
    );
    let prompt = h.last_prompt();
    assert!(
        prompt.contains("<function=computer>\n<parameter=action>\nscreenshot\n</parameter>"),
        "{prompt}"
    );
    assert!(prompt.contains("<tool_response>\n<|vision_start|>"));
    assert_eq!(prompt.matches("<|image_pad|>").count(), 64);
    assert_eq!(
        h.images.lock().unwrap().last().unwrap(),
        &[(16, 16, 256 * 1536)]
    );
    h.script("</think>\n\nDone.");
    let (status, _) = h.chat("");
    assert_eq!(status, 200);
    assert!(h.images.lock().unwrap().last().unwrap().is_empty());
}

#[test]
fn screenshot_and_streamed_action_use_the_checkpoint_protocol() {
    // Join the test harness's media macro and ChatML tools in a synthetic template.
    let (media, _) = VISION_TEMPLATE
        .split_once("{%- for m in messages %}")
        .unwrap();
    let tools = chat::TEST_TEMPLATE.replace("~ m.content ~", "~ render_content(m.content) ~");
    let fixture = format!("{media}{tools}");
    for moe in [false, true] {
        computer_turn(moe, ChatTemplate::from_parts(&fixture, None).unwrap().0);
        if let Some(root) = std::env::var_os("HOLO4_METADATA") {
            published(Path::new(&root), moe);
        }
    }
}

fn published(root: &Path, moe: bool) {
    let (name, tensors, shards, digest) = if moe {
        (
            "Holo4-35B-A3B",
            1026,
            26,
            "f011e20fec67da1c980230961f8af26555aa2fb11159d5f651bee90552ef605c",
        )
    } else {
        (
            "Holo4-27B",
            1184,
            18,
            "0d1d76a1671a12d558b1e97d05c7a5680cd79fa12830f1a6fcb86d281696f2e4",
        )
    };
    let dir = root.join(name);
    check_export(&dir, moe);
    let index = fs::read(dir.join("model.safetensors.index.json")).unwrap();
    assert_eq!(crate::synapse::recipe_cache::sha256_hex(&index), digest);
    assert_eq!(
        crate::safetensors::indexed_shards(&index).unwrap().len(),
        shards
    );
    let map = json::parse_json_bytes(&index).unwrap();
    assert_eq!(
        map.get("weight_map").unwrap().as_object().unwrap().len(),
        tensors
    );
    let text = ModelText::open(&dir).unwrap();
    // Compare every config field, including those the loader has no use for.
    fn sorted(mut v: JsonValue) -> JsonValue {
        if let JsonValue::Object(fields) = &mut v {
            fields.sort_by(|x, y| x.0.cmp(&y.0));
            for (_, value) in fields {
                *value = sorted(std::mem::replace(value, JsonValue::Null));
            }
        }
        v
    }
    assert_eq!(
        sorted(json::parse_json(&config(moe)).unwrap()),
        sorted(json::parse_json(&text.config_json().unwrap()).unwrap())
    );
    let cli = OneTurnTemplate::load(&text).unwrap().unwrap();
    for think in [true, false] {
        let prompt = cli
            .render(
                "<|vision_start|><|image_pad|><|vision_end|>Select",
                Some("Use tools"),
                think,
            )
            .unwrap();
        assert!(prompt.contains("<|vision_start|><|image_pad|><|vision_end|>Select"));
        assert_eq!(
            prompt.contains("Reasoning effort is set to xhigh"),
            think && !moe
        );
        assert!(prompt.ends_with(if think {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        }));
    }
    let tok = text.tokenizer_for(&text.spec().unwrap()).unwrap();
    for (token, id) in [
        ("<|im_end|>", 248046),
        ("<|endoftext|>", 248044),
        ("<|image_pad|>", 248056),
        ("<|video_pad|>", 248057),
    ] {
        assert_eq!(tok.encode(token, true), [id]);
    }
    let (source, cfg) = text.chat_template();
    assert_eq!(
        source.as_deref().unwrap(),
        cfg.unwrap().get("chat_template").unwrap().as_str().unwrap()
    );
    let (t, note) = ChatTemplate::load_model(&text).unwrap().unwrap();
    assert!(note.is_none() && t.supports_tools);
    assert_eq!(t.effort.advertised().is_empty(), moe);
    let body = json::parse_json(r#"{"messages":[{"role":"user","content":"first"},
        {"role":"assistant","content":"a","reasoning_content":"prior thought"},{"role":"user","content":"next"}]}"#).unwrap();
    let prompt = chat::render_chat(&t, &body).unwrap();
    assert!(prompt.reasoning_open);
    assert_eq!(prompt.text.contains("prior thought"), !moe);
    computer_turn(moe, t);
}

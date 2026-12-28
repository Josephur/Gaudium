//! Reads the heads of GGUF files and the configs of models in Rust and in Rattle, compares every answer bit by bit
//! and prints the times: `tools/rattle/cargo run --release --example files_rust_and_rattle -- [--times] [FILE or FOLDER ...]`.
use gaudium::gguf::rattle::{in_rattle, in_rust, Answer};
use gaudium::model_spec::{self, ModelSpec};
use gaudium::safetensors::MappedShard;
use gaudium_base::both::{self, race, Dice};
use std::collections::BTreeMap;
use std::hint::black_box;

fn text(out: &mut Vec<u8>, t: &[u8]) {
    out.extend((t.len() as u64).to_le_bytes());
    out.extend(t);
}

fn some_text(dice: &mut Dice) -> Vec<u8> {
    let mut t = String::new();
    (0..dice.below(9)).for_each(|_| t.push(['a', 'b', '.', '_', 'é', '🚀', '7'][dice.below(7)]));
    if dice.below(200) == 0 { vec![b'x', 0xff] } else { t.into_bytes() }
}

/// The elements of an array of `n` values of `kind`.
fn elements(dice: &mut Dice, kind: u32, n: usize, depth: usize, out: &mut Vec<u8>) {
    for _ in 0..n {
        match kind {
            8 => {
                let t = some_text(dice);
                text(out, &t)
            }
            9 => array(dice, depth + 1, out),
            _ => out.extend(dice.bytes([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][kind as usize])),
        }
    }
}

fn array(dice: &mut Dice, depth: usize, out: &mut Vec<u8>) {
    let kind = match dice.below(5) {
        // up to one level more than is allowed
        0 | 1 if depth < 6 => 9,
        2 => 8,
        _ => [0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12][dice.below(11)],
    };
    let n = dice.below(4);
    out.extend((if dice.below(300) == 0 { 13u32 } else { kind }).to_le_bytes());
    out.extend((n as u64).to_le_bytes());
    elements(dice, kind, n, depth, out);
}

/// A file of random shape, most of them right, and where its data begins.
fn file(dice: &mut Dice) -> (Vec<u8>, usize) {
    let (n_tensors, n_keys) = (dice.below(5), dice.below(7));
    let mut out = b"GGUF".to_vec();
    out.extend((if dice.below(100) == 0 { [0u32, 1, 4, 0x300_0000][dice.below(4)] } else { 2 + dice.below(2) as u32 }).to_le_bytes());
    out.extend((n_tensors as u64).to_le_bytes());
    let alignment = [1usize, 8, 32, 64, 4096][dice.below(5)];
    let aligned = dice.below(3) == 0;
    out.extend((n_keys as u64 + aligned as u64).to_le_bytes());
    for k in 0..n_keys {
        let mut name = some_text(dice);
        if dice.below(40) != 0 {
            name.extend(format!("key{k}").bytes());
        }
        text(&mut out, &name);
        let kind = if dice.below(200) == 0 { 13 + dice.below(9) as u32 } else { dice.below(13) as u32 };
        out.extend(kind.to_le_bytes());
        if kind < 13 {
            elements(dice, kind, 1, 0, &mut out);
        }
    }
    if aligned {
        text(&mut out, b"general.alignment");
        let kind = [4u32, 4, 4, 10, 11, 5, 0, 1, 6, 8][dice.below(10)];
        out.extend(kind.to_le_bytes());
        let odd = [0u64, 3, 1 << 31, u64::MAX, 1 << 30][dice.below(5)];
        let a = if dice.below(20) == 0 { odd } else { alignment as u64 };
        match kind {
            10 | 11 => out.extend(a.to_le_bytes()),
            0 | 1 => out.push(a as u8),
            6 => out.extend((a as f32).to_le_bytes()),
            8 => text(&mut out, b"32"),
            _ => out.extend((a as u32).to_le_bytes()),
        }
    }
    let alignment = if aligned { alignment } else { 32 };
    let mut at = 0;
    for k in 0..n_tensors {
        let mut name = some_text(dice);
        name.extend(format!("t{k}").bytes());
        text(&mut out, &name);
        let (kind, weights, bytes) = [(0u32, 1u64, 4u64), (1, 1, 2), (30, 1, 2), (8, 32, 34), (12, 256, 144), (43, 1, 1), (24, 1, 1)][dice.below(7)];
        let rank = if dice.below(100) == 0 { [0, 5][dice.below(2)] } else { 1 + dice.below(4) };
        let mut dims = Vec::new();
        for i in 0..rank {
            let blocks = 1 + dice.below(3) as u64;
            dims.push(match dice.below(300) {
                0 => [0, 1 << 40, u64::MAX][dice.below(3)],
                n if i == 0 && n > 5 => blocks * weights,
                _ => blocks,
            });
        }
        out.extend((rank as u32).to_le_bytes());
        dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
        out.extend((if dice.below(200) == 0 { [4u32, 31, 44, u32::MAX][dice.below(4)] } else { kind }).to_le_bytes());
        out.extend((at as u64 + (dice.below(150) == 0) as u64).to_le_bytes());
        let n = dims.iter().fold(1u64, |a, &d| a.saturating_mul(d)) / weights;
        at = (at + n.saturating_mul(bytes).min(1 << 16) as usize).next_multiple_of(alignment);
    }
    let head = out.len();
    if n_tensors > 0 {
        out.resize(out.len().next_multiple_of(alignment) + at, 7);
    }
    (out, head)
}

/// Every key that a config is asked for.
const KEYS: [&str; 120] = [
    "architectures", "attention_context_left", "attention_context_right", "attention_factor", "attention_k_eq_v",
    "audio_config", "audio_token_id", "beta_fast", "beta_slow", "bos_token_id", "core_end", "core_start", "d_rel",
    "eos_token_id", "factor", "final_logit_softcapping", "full_attention", "full_attention_interval", "gate_rank",
    "gaudium_embedding", "gaudium_pooling", "global_head_dim", "hc_count", "hc_lowrank", "head_dim",
    "heads_per_ngram", "hidden_act", "hidden_size", "hidden_size_per_layer_input", "image_token_id",
    "indexer_budget", "indexer_compress_ratio", "indexer_head_dim", "indexer_kv_heads", "indexer_n_heads",
    "intermediate_size", "layer_norm_eps", "layer_rope_theta", "layer_types", "linear_conv_kernel_dim",
    "linear_key_head_dim", "linear_num_key_heads", "linear_num_value_heads", "linear_value_head_dim",
    "local_layer_ids", "log_scaling_alpha", "log_scaling_n_floor", "loop_config",
    "make_ngram_vocab_size_divisible_by", "max_position_embeddings", "merge_size", "mlp_gate_softcap",
    "mlp_up_softcap", "model_max_length", "model_type", "moe_intermediate_size", "mtp", "mtp_num_hidden_layers",
    "n_layers_per_attn_res_block", "n_routed_experts", "ngram_size", "ngram_vocab_size_base", "norm_topk_prob",
    "num_attention_heads", "num_experts", "num_experts_per_tok", "num_global_key_value_heads", "num_hidden_layers",
    "num_key_value_heads", "num_kv_shared_layers", "num_mtp_layers", "num_passes",
    "original_max_position_embeddings", "out_hidden_size", "output_gate_type", "output_multiplier", "pad_token_id",
    "partial_rotary_factor", "patch_size", "patch_temporal", "ple_conv_kernel_size", "ple_embed_dim",
    "ple_layer_ids", "pos_emb_height", "pos_emb_width", "post_norm_eps", "projector_hidden_act",
    "projector_hidden_size", "qk_l2_clip_threshold", "qk_scale_factor", "quantization_config", "rel_extent",
    "rel_l2_clip_threshold", "rms_norm_eps", "rope_parameters", "rope_scaling", "rope_theta", "rope_type",
    "route_scale", "sconv_kernel_size", "seed", "shared_expert_intermediate_size", "sliding_attention",
    "sliding_window", "sliding_window_size", "split_ngram_parts", "text_config", "tie_word_embeddings", "type",
    "unpadded_vocab_size", "use_bidirectional_attention", "use_double_wide_mlp", "use_ij_pos_encoding",
    "video_compression_ratio", "video_token_id", "vision_config", "vision_end_token_id", "vision_start_token_id",
    "vocab_size", "vocab_size_per_layer_input",
];

/// What the strings of a config are compared with, and others.
const NAMES: [&str; 38] = [
    "Inkling2ForCausalLM", "inkling2", "inkling2_loop", "MuseGlimmerForConditionalGeneration", "muse_glimmer", "muse_glimmer_text",
    "Gemma4AssistantForCausalLM", "gemma4_assistant", "Gemma4UnifiedForConditionalGeneration", "gemma4", "gemma4_text", "Qwen4MoeForCausalLM",
    "Qwen4ExpForCausalLM", "qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text", "Qwen3_5MoeForConditionalGeneration",
    "qwen3_5_moe_text", "qwen3_5_moe", "Qwen3MoeForCausalLM", "qwen3_moe", "Qwen3_5ForConditionalGeneration", "qwen3_5_text",
    "Qwen3ForCausalLM", "qwen3", "qwen3vl", "qwen3_vl", "Qwen3Embedding", "", "yarn", "default", "mrope", "linear", "sigmoid", "vision", " Mean_Tokens ", "é\\u00e9",
];

const LAYERS: [&str; 5] = ["full_attention", "sliding_attention", "linear_attention", "indexed_attention", "other"];

fn number(dice: &mut Dice) -> String {
    match dice.below(12) {
        0 => ["0", "-1", "-0.0", "1e400", "-1e400", "1.5", "4294967295", "9223372036854775807", "-9223372036854775808", "9223372036854775808", "4503599627370495.5", "1e19", "65536", "65537"][dice.below(14)].into(),
        1 => format!("{}.0", dice.below(300)),
        2 => format!("{:?}", dice.below(4000) as f64 / 1000.0),
        n => dice.below(if n < 7 { 5 } else { 9000 }).to_string(),
    }
}

/// The value of a key, mostly of the type that it should have.
fn value(dice: &mut Dice, key: &str, depth: usize) -> String {
    let list = |dice: &mut Dice, one: &dyn Fn(&mut Dice) -> String| format!("[{}]", (0..dice.below(7)).map(|_| one(dice)).collect::<Vec<_>>().join(","));
    let name = |dice: &mut Dice| format!("\"{}\"", NAMES[dice.below(NAMES.len())]);
    if dice.below(25) == 0 {
        return ["null", "true", "[]", "{}", "\"7\"", "[[1],{\"a\":[2]}]"][dice.below(6)].into();
    }
    match key {
        "num_hidden_layers" => dice.below(9).to_string(),
        "text_config" | "vision_config" | "audio_config" | "quantization_config" | "loop_config" | "mtp" if depth < 2 => object(dice, depth + 1),
        "rope_parameters" | "rope_scaling" | "sliding_attention" | "full_attention" if depth < 4 => {
            let kind = if dice.below(4) == 0 { name(dice) } else { ["\"yarn\"", "\"default\"", "\"\""][dice.below(3)].into() };
            let mut t = format!("{{\"{}\":{kind}", ["rope_type", "type"][dice.below(2)]);
            for key in ["rope_theta", "partial_rotary_factor", "factor", "original_max_position_embeddings", "beta_fast", "beta_slow", "attention_factor", "sliding_attention", "full_attention"] {
                if dice.below(2) == 0 {
                    t += &format!(",\"{key}\":{}", value(dice, key, depth + 1));
                }
            }
            t + "}"
        }
        "architectures" => list(dice, &name),
        "model_type" | "rope_type" | "type" | "output_gate_type" | "hidden_act" | "projector_hidden_act" | "gaudium_pooling" | "use_bidirectional_attention" => name(dice),
        "layer_types" => list(dice, &|dice| if dice.below(30) == 0 { "3".into() } else { format!("\"{}\"", LAYERS[dice.below(5)]) }),
        "local_layer_ids" | "ple_layer_ids" | "layer_rope_theta" => list(dice, &number),
        "eos_token_id" if dice.below(2) == 0 => list(dice, &number),
        _ if key.starts_with("use_") || key.starts_with("tie_") || key.starts_with("norm_topk") || key.ends_with("k_eq_v") || key == "gaudium_embedding" => ["true", "false"][dice.below(2)].into(),
        _ => number(dice),
    }
}

fn object(dice: &mut Dice, depth: usize) -> String {
    let (mut t, each) = (String::from("{"), 1 + dice.below(4));
    let from = dice.below(KEYS.len());
    for i in 0..KEYS.len() {
        // in another order each time, and now and then twice
        let key = KEYS[(from + i * 37) % KEYS.len()];
        let times = if dice.below(4) >= each { 0 } else { 1 + (dice.below(40) == 0) as usize };
        for _ in 0..times {
            t += &format!("{}\"{key}\":{}", if t.len() > 1 { "," } else { "" }, value(dice, key, depth));
        }
    }
    t + "}"
}

fn check_config(t: &str, seen: &mut Said) -> bool {
    let (a, same) = both::compare(both::Part::ModelSpec, t.len(), || model_spec::rattle::Answer(ModelSpec::from_config_json_in_rust(t)), || model_spec::rattle::Answer(model_spec::rattle::from_config_json(t)));
    let what = match &a.0 {
        Ok(s) => format!("config of {:?}{}", s.family, if s.rope_yarn.is_some() { " with yarn" } else { "" }),
        Err(e) => format!("config refused: {}", e.to_string().split(' ').filter(|w| !w.contains(['\'', '=']) && w.bytes().all(|c| !c.is_ascii_digit())).take(8).collect::<Vec<_>>().join(" ")),
    };
    *seen.entry(what).or_default() += 1;
    same
}

fn config_answers(dice: &mut Dice, real: &[String], seen: &mut Said) {
    for round in 0..40_000 {
        let mut t = if round % 8 == 0 && !real.is_empty() { real[dice.below(real.len())].clone() } else { object(dice, 0) };
        check_config(&t, seen);
        // another value or another name for one of its keys
        for _ in 0..2 {
            let key = format!("\"{}\":", KEYS[dice.below(KEYS.len())]);
            if let Some(at) = t.find(&key) {
                let name = &key[1..key.len() - 2];
                let new = if dice.below(3) == 0 { format!("\"{name}_\":") } else { format!("{key}{},\"{name}\":", value(dice, name, 1)) };
                t.replace_range(at..at + key.len(), &new);
                check_config(&t, seen);
            }
        }
        let at = dice.below(t.len());
        if t.is_char_boundary(at) && t.is_char_boundary(at + 1) {
            t.replace_range(at..at + 1, ["", "}", "]", ",", "1", "\"", "{"][dice.below(7)]);
            check_config(&t, seen);
        }
    }
    // more entries than there is room for at first
    for n in [511usize, 512, 513, 40_000] {
        let list = vec!["3"; n].join(",");
        check_config(&format!(r#"{{"model_type":"qwen4_moe","num_hidden_layers":{n},"ple_layer_ids":[{list},2],"eos_token_id":[{list},9]}}"#), seen);
        check_config(&format!(r#"{{"model_type":"muse_glimmer","layer_types":[{}],"rope_theta":7}}"#, vec!["\"sliding_attention\",\"x\\u0079\""; n].join(",")), seen);
    }
}

/// What is said of refused files, without the names and numbers in it.
type Said = BTreeMap<String, usize>;

fn check(b: &[u8], said: &mut Said) -> bool {
    let (a, same) = both::compare(both::Part::Gguf, b.len(), || in_rust(b, "a"), || in_rattle(b, "a"));
    let kind = |m: &str| m.split(' ').filter(|w| w.len() > 1 && w.bytes().all(|c| c.is_ascii_alphabetic() || b"-,:()".contains(&c))).collect::<Vec<_>>().join(" ");
    *said.entry(a.message().map_or("read".into(), kind)).or_default() += 1;
    same
}

fn answers(dice: &mut Dice, said: &mut Said) {
    for _ in 0..120_000 {
        let (mut b, head) = file(dice);
        check(&b, said);
        for _ in 0..3 {
            let at = dice.below(head);
            match dice.below(6) {
                0 => b[at] = dice.next() as u8,
                1 => b[at] = b[at].wrapping_add(1),
                2 => b[at] = 0xff,
                3 => b[at] = 0,
                4 => drop(b.remove(at)),
                _ => b.truncate(at.max(1)),
            }
            check(&b, said);
            if b.len() < head {
                break;
            }
        }
    }
    // every length of one file, and every byte of it at the values that lengths and types break at
    let (whole, head) = loop {
        let (b, head) = file(dice);
        if head > 400 && in_rust(&b, "a").is_ok() {
            break (b, head);
        }
    };
    for n in 0..whole.len() {
        check(&whole[..n], said);
    }
    for at in 0..head {
        for v in [0, 1, 2, 7, 8, 9, 12, 13, 31, 0x7f, 0x80, 0xff] {
            let mut b = whole.clone();
            b[at] = v;
            check(&b, said);
        }
    }
}

fn main() {
    let (mut files, mut configs) = (Vec::new(), Vec::new());
    let only_times = std::env::args().any(|a| a == "--times");
    for arg in std::env::args_os().skip(1).filter(|a| a != "--times") {
        let path = std::path::PathBuf::from(arg);
        let mut all: Vec<_> = if path.is_dir() { std::fs::read_dir(&path).unwrap().map(|e| e.unwrap().path()).collect() } else { vec![path] };
        all.sort();
        configs.extend(all.iter().filter(|p| p.file_name().is_some_and(|n| n == "config.json")).map(|p| std::fs::read_to_string(p).unwrap()));
        files.extend(all.into_iter().filter(|p| p.extension().is_some_and(|e| e == "gguf")).map(|p| (MappedShard::open(&p).unwrap(), p)));
    }
    let (mut dice, mut said) = (Dice(1207), Said::new());
    if !only_times {
        answers(&mut dice, &mut said);
        config_answers(&mut dice, &configs, &mut said);
    }
    configs.iter().for_each(|t| assert!(check_config(t, &mut said)));
    files.iter().for_each(|f| assert!(check(f.0.as_bytes(), &mut said)));
    said.iter().for_each(|(what, n)| println!("{n:8} {what}"));
    println!("\n| Part | Bytes | Rust | Rattle | Rattle / Rust |\n|---|---|---|---|---|");
    let mut good = |least: usize, most: usize| loop {
        let b = file(&mut dice).0;
        if b.len() > least && b.len() < most && in_rust(&b, "a").is_ok() {
            break b;
        }
    };
    let (tiny, small) = (good(100, 300), good(600, usize::MAX));
    let one = |name: &str, b: &[u8]| {
        let time = |f: fn(&[u8], &str) -> Answer| move || drop(black_box(f(black_box(b), "a")));
        race(name, b.len(), time(in_rust), time(in_rattle));
    };
    one("gguf, tiny", &tiny);
    one("gguf, small", &small);
    files.iter().for_each(|(b, path)| one(&format!("gguf, {}", path.file_name().unwrap().to_string_lossy()), b.as_bytes()));
    for t in &configs {
        let ask = |f: fn(&str) -> Result<ModelSpec, model_spec::SpecError>| move || drop(black_box(f(black_box(t))));
        let name = ModelSpec::from_config_json_in_rust(t).map_or("a refused config".into(), |s| format!("config of {:?}", s.family));
        race(&name, t.len(), ask(ModelSpec::from_config_json_in_rust), ask(model_spec::rattle::from_config_json));
    }
    print!("\n{}", both::report());
}

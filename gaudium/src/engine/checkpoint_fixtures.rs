//! Small made-up checkpoints for the host tests of the loaders.
//!
//! Host contracts retained from befd9c99a for #783–#785. These are tensor
//! fragments, sufficient for discovery and host reads, never runnable checkpoints.
//! Head discovery alone does not validate the layer's shapes or expert weights.

use std::fs;
use std::path::Path;

use super::fp8_pack::matrix_bf16;
use super::qwen3::open_weights;
use super::qwen3::spec::{mtp, SpecConfig, SpecMethod};
use super::test_dir::{write_st, TestDir};
use crate::gguf::{tests::Builder, GgmlType};
use crate::safetensors::SafetensorsStore;

fn native() -> SpecConfig {
    SpecConfig { method: SpecMethod::Mtp { tree: None, reference: vec![], draft_vocab: 0 }, draft_k: vec![1] }
}

fn f32s(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

// Small integers here are exactly representable, with no rounding needed.
pub(super) fn bf16s(values: &[u8]) -> Vec<u8> {
    values.iter().flat_map(|&v| (((v as f32).to_bits() >> 16) as u16).to_le_bytes()).collect()
}

#[test]
fn dense_gguf_preserves_qk_norm_precision_and_refuses_native_drafting() {
    let dir = TestDir::new("dense");
    let path = dir.join("model.gguf");
    let mut b = Builder::new();
    b.kv_str("general.architecture", "qwen3");
    for role in ["attn_q_norm", "attn_k_norm", "ffn_norm"] {
        b.tensor(&format!("blk.1.{role}.weight"), &[2], GgmlType::F32, f32s(&[1.001, 2.]));
    }
    fs::write(&path, b.build()).unwrap();
    let store = open_weights(&path, None, false).unwrap();
    for role in ["q_norm", "k_norm"] {
        let name = format!("model.layers.1.self_attn.{role}.weight");
        assert_eq!(store.get(&name).unwrap().dtype, "F32");
        assert_eq!(&*store.tensor_data(&name).unwrap(), f32s(&[1.001, 2.]));
    }
    assert_eq!(
        &*store.tensor_data("model.layers.1.post_attention_layernorm.weight").unwrap(),
        bf16s(&[1, 2])
    );
    let err = open_weights(&path, Some(&native()), false).err().unwrap();
    assert!(err.contains("dense qwen3 GGUF"), "{err}");
}

fn hybrid(arch: &str, trunk: u32, next: u32) -> Builder {
    let mut b = Builder::new();
    b.kv_str("general.architecture", arch);
    for (key, value) in [
        ("block_count", trunk + next),
        ("nextn_predict_layers", next),
        ("embedding_length", 2),
        ("ssm.group_count", 2),
        ("ssm.time_step_rank", 6),
        ("ssm.state_size", 1),
        ("ssm.inner_size", 12),
    ] {
        b.kv_u32(&format!("{arch}.{key}"), value);
    }
    b
}

#[test]
fn routed_gguf_groups_pairs_of_channels_and_slices_draft_experts() {
    let dir = TestDir::new("routed");
    let path = dir.join("model.gguf");
    let mut b = hybrid("qwen35moe", 1, 1);
    let seq = |n| bf16s(&(0..n).collect::<Vec<_>>());
    b.tensor("blk.0.attn_qkv.weight", &[2, 16], GgmlType::BF16, seq(32))
        .tensor("blk.0.ssm_out.weight", &[12, 2], GgmlType::BF16, seq(24))
        .tensor("blk.1.ffn_down_exps.weight", &[3, 2, 2], GgmlType::BF16, seq(12))
        .tensor("blk.1.ffn_gate_inp_shexp.weight", &[2], GgmlType::BF16, seq(2))
        .tensor("blk.1.nextn.enorm.weight", &[2], GgmlType::BF16, bf16s(&[1, 2]))
        .tensor("blk.1.nextn.hnorm.weight", &[2], GgmlType::BF16, bf16s(&[3, 4]))
        .tensor("blk.1.nextn.shared_head_norm.weight", &[2], GgmlType::BF16, bf16s(&[5, 6]));
    fs::write(&path, b.build()).unwrap();
    let store = open_weights(&path, None, false).unwrap();
    let check = |name: &str, shape: &[u64], values: &[u8]| {
        assert_eq!(store.get(name).unwrap().shape, shape, "{name}");
        assert_eq!(&*store.tensor_data(name).unwrap(), bf16s(values), "{name}");
    };
    // Q and K stay first. Three value heads per key, two channels per head.
    // Stored heads 0,2,4 belong to key 0 and 1,3,5 to key 1.
    check(
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        &[16, 2],
        &[
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27, 12, 13, 14, 15, 20, 21, 22,
            23, 28, 29, 30, 31,
        ],
    );
    check(
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        &[2, 12],
        &[0, 1, 4, 5, 8, 9, 2, 3, 6, 7, 10, 11, 12, 13, 16, 17, 20, 21, 14, 15, 18, 19, 22, 23],
    );
    check("mtp.layers.0.mlp.experts.0.down_proj.weight", &[2, 3], &[0, 1, 2, 3, 4, 5]);
    check("mtp.layers.0.mlp.experts.1.down_proj.weight", &[2, 3], &[6, 7, 8, 9, 10, 11]);
    check("mtp.layers.0.mlp.shared_expert_gate.weight", &[1, 2], &[0, 1]);
    check("mtp.pre_fc_norm_embedding.weight", &[2], &[0, 1]);
    check("mtp.pre_fc_norm_hidden.weight", &[2], &[2, 3]);
    check("mtp.norm.weight", &[2], &[4, 5]);
}

#[test]
fn sidecars_are_filtered_before_ranking_and_never_replace_the_trunk() {
    let dir = TestDir::new("sidecars");
    let path = dir.join("model.gguf");
    let mut trunk = hybrid("qwen35", 1, 0);
    trunk.tensor("output.weight", &[2, 1], GgmlType::BF16, bf16s(&[3, 4]));
    fs::write(&path, trunk.build()).unwrap();
    let add = |file: &str, arch, layers, ty, data| {
        let mut b = hybrid(arch, layers, 1);
        b.tensor(&format!("blk.{layers}.nextn.eh_proj.weight"), &[4, 2], ty, data).tensor(
            "output.weight",
            &[2, 1],
            GgmlType::BF16,
            bf16s(&[9, 9]),
        );
        fs::write(dir.join(file), b.build()).unwrap();
    };
    fs::write(dir.join("mtp-0.gguf"), b"broken").unwrap();
    add("mtp-1.gguf", "qwen35moe", 1, GgmlType::BF16, bf16s(&[1; 8]));
    add("mtp-2.gguf", "qwen35", 2, GgmlType::BF16, bf16s(&[2; 8]));
    let err = open_weights(&path, Some(&native()), false).err().unwrap();
    assert!(err.contains("no matching mtp"), "{err}");
    let check = |marker| {
        let store = open_weights(&path, Some(&native()), false).unwrap();
        assert_eq!(&*store.tensor_data("mtp.fc.weight").unwrap(), bf16s(&[marker; 8]));
        assert_eq!(&*store.tensor_data("lm_head.weight").unwrap(), bf16s(&[3, 4]));
    };
    add("mtp-3.gguf", "qwen35", 1, GgmlType::F16, 0x4200u16.to_le_bytes().repeat(8));
    check(3);
    add("mtp-4.gguf", "qwen35", 1, GgmlType::F32, f32s(&[4.; 8]));
    check(4);
    add("mtp-6.gguf", "qwen35", 1, GgmlType::BF16, bf16s(&[6; 8]));
    add("mtp-5.gguf", "qwen35", 1, GgmlType::BF16, bf16s(&[5; 8]));
    check(5); // equal precision breaks ties by filename, irrespective of creation order
    let mut own = hybrid("qwen35", 1, 1);
    own.tensor("blk.1.nextn.eh_proj.weight", &[4, 2], GgmlType::F32, f32s(&[7.; 8])).tensor(
        "output.weight",
        &[2, 1],
        GgmlType::BF16,
        bf16s(&[3, 4]),
    );
    fs::write(&path, own.build()).unwrap();
    check(7); // the embedded head wins even when a BF16 sidecar exists
}

// No unindexed fallback file. The other entries only need to satisfy head discovery.
const HEAD_SHARD: &str = "model-00001-of-00001.safetensors";

fn write_head(dir: &Path, missing_index: Option<&str>, missing_shard: Option<&str>) {
    let mut tensors =
        vec![("mtp.fc.weight".to_owned(), "BF16", vec![2, 4], bf16s(&[1, 2, 3, 4, 5, 6, 7, 8]))];
    for role in [
        "pre_fc_norm_embedding",
        "pre_fc_norm_hidden",
        "norm",
        "layers.0.input_layernorm",
        "layers.0.post_attention_layernorm",
        "layers.0.self_attn.q_norm",
        "layers.0.self_attn.k_norm",
        "layers.0.self_attn.q_proj",
        "layers.0.self_attn.k_proj",
        "layers.0.self_attn.v_proj",
        "layers.0.self_attn.o_proj",
    ] {
        tensors.push((format!("mtp.{role}.weight"), "BF16", vec![1], bf16s(&[1])));
    }
    let map = tensors
        .iter()
        .filter(|(name, ..)| Some(name.as_str()) != missing_index)
        .map(|(name, ..)| format!(r#""{name}":"{HEAD_SHARD}""#))
        .collect::<Vec<_>>();
    fs::write(dir.join("model.safetensors.index.json"), format!(r#"{{"weight_map":{{{}}}}}"#, map.join(",")))
        .unwrap();
    tensors.retain(|(name, ..)| Some(name.as_str()) != missing_shard);
    write_st(&dir.join(HEAD_SHARD), &tensors);
}

#[test]
fn native_head_checks_shard_headers_even_when_the_index_promises_every_tensor() {
    let dir = TestDir::new("native");
    write_head(&dir, None, None);
    assert!(!dir.join("model.safetensors").exists());
    mtp::check_checkpoint(&dir).unwrap();
    let store = open_weights(&dir, Some(&native()), false).unwrap();
    assert_eq!(store.get("mtp.fc.weight").unwrap().shard_name, HEAD_SHARD);
    drop(store);
    fs::remove_file(dir.join("model.safetensors.index.json")).unwrap();
    assert!(SafetensorsStore::open(&*dir).is_err());

    // An incomplete index can rule out a head even if the shard has every tensor.
    write_head(&dir, Some("mtp.fc.weight"), None);
    assert!(SafetensorsStore::open(&*dir).unwrap().find("mtp.fc.weight").is_some());
    assert!(mtp::check_checkpoint(&dir).unwrap_err().contains("mtp.fc.weight"));

    // A complete index cannot vouch for a missing entry in the actual shard.
    for missing in ["mtp.fc.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.layers.0.self_attn.o_proj.weight"]
    {
        write_head(&dir, None, Some(missing));
        open_weights(&dir, None, false).unwrap();
        let preflight = mtp::check_checkpoint(&dir).unwrap_err();
        let load = open_weights(&dir, Some(&native()), false).err().unwrap();
        for err in [preflight, load] {
            assert!(err.contains(missing), "{err}");
        }
    }
}

#[test]
fn hybrid_fusion_rows_pair_embedding_and_hidden_columns_in_both_formats() {
    let dir = TestDir::new("fusion");
    write_head(&dir, None, None);
    let indexed = SafetensorsStore::open(&*dir).unwrap();
    let file = dir.join("model.gguf");
    let mut b = hybrid("qwen35", 1, 1);
    b.tensor("blk.1.nextn.eh_proj.weight", &[4, 2], GgmlType::F32, f32s(&[1., 2., 3., 4., 5., 6., 7., 8.]));
    fs::write(&file, b.build()).unwrap();
    let embedded = open_weights(&file, Some(&native()), false).unwrap();
    for store in [&indexed, &embedded] {
        // Checkpoint [hidden, 2 * hidden]. Each output row has the embedding
        // columns first, then the hidden columns.
        let matrix = matrix_bf16(store, "mtp.fc.weight", [2, 4]).unwrap();
        assert_eq!(matrix.len(), 16);
        let (row0, row1) = matrix.split_at(8);
        assert_eq!([&row0[..4], &row1[..4]].concat(), bf16s(&[1, 2, 5, 6]));
        assert_eq!([&row0[4..], &row1[4..]].concat(), bf16s(&[3, 4, 7, 8]));
        assert!(matrix_bf16(store, "mtp.fc.weight", [4, 2]).is_err());
    }

    // A tensor name and shape can both be present with one row missing.
    drop(indexed);
    write_st(&dir.join(HEAD_SHARD), &[("mtp.fc.weight".into(), "BF16", vec![2, 4], bf16s(&[1, 2, 3, 4]))]);
    let short = SafetensorsStore::open(&*dir).unwrap();
    let err = matrix_bf16(&short, "mtp.fc.weight", [2, 4]).unwrap_err();
    assert!(err.contains("mtp.fc.weight") && err.contains("8 bytes"), "{err}");
}

#[test]
fn inkling_gguf_restores_tap_order_query_pairs_and_scaled_gate_up_rows() {
    use super::inkling2::{gguf_source::GgufSource, packer::IkSource};
    use crate::gguf::Gguf;
    use std::sync::Arc;

    let dir = TestDir::new("inkling");
    let path = dir.join("model.gguf");
    let mut b = Builder::new();
    b.kv_str("general.architecture", "inkling2")
        .kv_u32("inkling2.loop.start", 3)
        .kv_u32("inkling2.shortconv.l_cache", 3);
    let mut tensor = |name: &str, shape: &[u64], values: &[u8]| {
        b.tensor(name, shape, GgmlType::BF16, bf16s(values));
    };
    tensor("token_embd_norm.weight", &[2], &[1, 1]);
    tensor("blk.3.loop_msg_query.weight", &[2, 4], &[1, 2, 3, 4, 5, 6, 7, 8]);
    tensor("blk.4.loop_msg_query.weight", &[2, 4], &[9, 10, 11, 12, 13, 14, 15, 16]);
    tensor("blk.3.attn_k_conv.weight", &[3, 2], &[1, 2, 3, 4, 5, 6]);
    tensor("blk.3.attn_rel_bias.weight", &[2, 3], &[1, 2, 3, 4, 5, 6]);
    tensor(
        "blk.3.ffn_gate_up_exps.weight",
        &[2, 4, 2],
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
    );
    b.tensor("blk.3.ffn_gate_up_exps.scale", &[2], GgmlType::F32, f32s(&[1., 2.]));
    fs::write(&path, b.build()).unwrap();
    let src = GgufSource::new(Arc::new(Gguf::open(&path).unwrap())).unwrap();
    assert_eq!(src.f32s("middle_cycle_cross_pass_queries", 8).unwrap(), [1., 2., 7., 8., 9., 10., 15., 16.]);
    assert_eq!(
        src.f32s("middle_cycle_cross_pass_kv_queries", 8).unwrap(),
        [3., 4., 5., 6., 11., 12., 13., 14.]
    );
    assert_eq!(src.f32s("layers.3.attn.k_sconv.static_w", 6).unwrap(), [3., 6., 2., 5., 1., 4.]);
    let rel = "layers.3.attn.rel_logits_proj.proj";
    assert_eq!(&*src.bf16(rel, &[2, 3]).unwrap(), bf16s(&[1, 3, 5, 2, 4, 6]));
    assert!(src.bf16(rel, &[3, 2]).is_err());
    let experts = src.experts(3, "w13", 2, 4, 2).unwrap();
    for (e, expected) in [[1, 2, 5, 6, 3, 4, 7, 8], [18, 20, 26, 28, 22, 24, 30, 32]].iter().enumerate() {
        let mut got = [0; 16];
        for (r, row) in got.chunks_exact_mut(4).enumerate() {
            experts.decode(e, r, row).unwrap();
        }
        assert_eq!(got.as_slice(), bf16s(expected));
    }
}

pub(super) const LEGACY_TABLE: &str = include_str!("../../tests/data/qwen/kv_scales.txt");

#[test]
fn calibration_file_preserves_prompt_maxima_and_provenance() {
    use crate::core::kv_cache::KvCalibration;

    let dir = TestDir::new("kv_calibration");
    let file = dir.join("chosen.txt");
    let mut measured = KvCalibration::default();
    measured.observe(7, &[2.; 4], &[0.5; 4]);
    measured.observe(3, &[16., 1., 3., 2.], &[1., 8., 2., 1.]);
    measured.observe(3, &[2., 12., 1., 4.], &[0., 1., 4., 2.]);
    measured.notes.push("model synthetic, 2 prompts, 9 rows, weights Bf16".into());
    measured.note_texts("token ids");
    measured.store(&file).unwrap();
    assert_eq!(std::fs::read_to_string(&file).unwrap(), LEGACY_TABLE);

    let loaded = KvCalibration::load(&file).unwrap();
    assert_eq!(loaded.layers, measured.layers);
    assert!(loaded.notes.ends_with(&measured.notes));
    assert_eq!(loaded.id(), measured.id());
    assert_eq!(loaded.layers[&3].k, [16., 12., 3., 4.]);
    assert_eq!(loaded.layers[&3].v, [1., 8., 4., 2.]);
    assert_eq!(loaded.layers[&7].v, [0.5; 4]);
}

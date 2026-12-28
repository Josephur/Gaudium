//! Tests of the DFlash2 drafter sections (`engine::shared::drafts::dflash2`) on this family's verify step.

use crate::engine::shared::drafts::dspine::tests::target_27b;
use crate::engine::shared::drafts::dflash2::tests::*;
use crate::engine::shared::drafts::dflash2::*;
use super::dflash2_step::*;
use crate::safetensors::SafetensorsStore;
use crate::synapse::graph::GraphBuilder;

#[test]
fn the_block_kernel_runs_only_rows_past_one_block() {
    assert_eq!(conv_blocks(8, 8), None);
    assert_eq!(conv_blocks(1, 8), None);
    assert_eq!(conv_blocks(16, 8), Some(8));
    assert_eq!(conv_blocks(9, 8), Some(8));
    // a block of 0 rows never reaches the kernel as 0
    assert_eq!(conv_blocks(4, 0), Some(1));
    assert_eq!(conv_blocks(u64::MAX, u64::MAX - 1), Some(u32::MAX));
}

#[test]
fn the_count_of_layers_is_bounded() {
    // (without the list of kinds, which must have as many entries)
    let kinds = CFG_27B.split_once("\"layer_types\"").unwrap();
    let config = format!("{}{}", kinds.0, kinds.1.split_once("],").unwrap().1);
    crate::model_spec::assert_layers_bounded(&config, r#""num_hidden_layers": 5"#, |t| DFlash2Cfg::from_json(t).map(|c| c.nl as u64));
}

#[test]
fn config_contract_is_read_and_checked() {
    let c = DFlash2Cfg::from_json(CFG_27B).unwrap();
    assert_eq!(c.block, 8);
    assert_eq!(c.nl, 5);
    assert_eq!(c.kp, 1280);
    assert_eq!(c.mask_id, 248070);
    assert_eq!(c.window, 2048);
    assert_eq!(c.taps, vec![5, 19, 33, 47, 61]);
    c.check_target(&target_27b()).unwrap();

    // a checkpoint that turns the window off attends to the whole context
    let full = CFG_27B.replace(
        "\"use_sliding_window\": true",
        "\"use_sliding_window\": false",
    );
    assert!(DFlash2Cfg::from_json(&full).unwrap().window > 1 << 20);
    // anything the device graph does not implement fails loudly
    for (from, to) in [
        ("\"block_size\": 8", "\"block_size\": 16"),
        ("\"conv_group_size\": 16", "\"conv_group_size\": 8"),
        ("\"conv_kernel_size\": 2", "\"conv_kernel_size\": 3"),
        ("\"selector_rank\": 256", "\"selector_rank\": 128"),
        ("\"selector_top_k\": 16", "\"selector_top_k\": 8"),
        ("\"head_dim\": 128", "\"head_dim\": 256"),
        ("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 0"),
        (
            "\"sliding_attention\", \"sliding_attention\",\n",
            "\"full_attention\", \"sliding_attention\",\n",
        ),
    ] {
        assert!(CFG_27B.contains(from), "{from}");
        assert!(
            DFlash2Cfg::from_json(&CFG_27B.replace(from, to)).is_err(),
            "{from}"
        );
    }
    // causal 16Q/2KV DFlash2 (Qwen4-35B-A3B-Dflash2) parses cleanly and selects g2q8 + causal kernels
    let q4_df = CFG_27B
        .replace("\"is_causal\": false", "\"is_causal\": true")
        .replace("\"hidden_size\": 5120", "\"hidden_size\": 2048")
        .replace("\"intermediate_size\": 17408", "\"intermediate_size\": 6144")
        .replace("\"num_attention_heads\": 32", "\"num_attention_heads\": 16")
        .replace("\"num_key_value_heads\": 8", "\"num_key_value_heads\": 2")
        .replace("[5, 19, 33, 47, 61]", "[19, 23, 27, 31, 35]");
    let c4 = DFlash2Cfg::from_json(&q4_df).unwrap();
    assert_eq!((c4.n_heads, c4.n_kv_heads, c4.gq(), c4.is_causal), (16, 2, 8, true));
    assert_eq!(c4.q_dim(), 2048);
    assert_eq!(c4.kv_dim(), 256);
    assert!(c4.extra_elfs().contains(&"GAUDIUM_DFAPREP_G2Q8_ELF"));
    assert!(c4.extra_elfs().contains(&"GAUDIUM_DFPOST_G2Q8_ELF"));
    assert!(c4.extra_elfs().contains(&"GAUDIUM_DSSOFT_ELF"));
    // a block drafter without convolutions and selector is another drafter
    let plain = CFG_27B
        .replace("\"conv_group_size\": 16, ", "")
        .replace("\"selector_rank\": 256, ", "");
    assert!(DFlash2Cfg::from_json(&plain).is_err());
    // a drafter for another target is refused
    let other = CFG_27B.replace("\"hidden_size\": 5120", "\"hidden_size\": 4096");
    assert!(DFlash2Cfg::from_json(&other)
        .unwrap()
        .check_target(&target_27b())
        .is_err());
}

#[test]
fn tensor_names_are_classified_for_the_device_plan() {
    assert!(is_drafter_kv("D0_kcache") && is_drafter_kv("D4_vcache"));
    assert!(!is_drafter_kv("L3_kcache") && !is_drafter_kv("D0_qb"));
    for w in [
        "df_W_fc",
        "df_w_final",
        "df_W_hp",
        "df_pred",
        "df_succ",
        "D2_W_gate",
        "D0_W_ac",
        "D4_W_mc",
        "D1_ac_base0",
        "D3_mc_base1",
        "D0_qn_w",
        "rope128_s",
    ] {
        assert!(is_drafter_weight(w), "{w}");
    }
    for a in [
        "D0_q",
        "D0_sc",
        "D0_acoef",
        "D0_acoef_bf",
        "D0_hc",
        "blk_drafts",
        "blk_hf",
        "ctx_cat",
        "L0_W_o",
        "D0_kcache",
    ] {
        assert!(!is_drafter_weight(a), "{a}");
    }
}

#[test]
fn step_graph_appends_the_drafter_to_the_verify_core() {
    let spec = target_27b();
    let dc = DFlash2Cfg::from_json(CFG_27B).unwrap();
    let gb = build_step_graph(&spec, &dc, 4096, 1, 6, 8, &[]);
    let specs = gb.persistent_tensor_specs();
    let count = |n: &str| specs.iter().filter(|t| t.0 == n).count();
    // the drafter binds the verify core's own tensors (no second tensor of the same name)
    for n in [
        "L5_out",
        "L61_out",
        "cursor",
        "cursor_out",
        "tokens",
        "a_out",
        "sp_depth",
        "embed_table",
        "W_lm",
        "D0_kcache",
        "D4_vcache",
        "D0_W_k",
    ] {
        assert_eq!(count(n), 1, "{n}");
    }
    let all = gb.all_tensor_specs();
    let all_dims = |n: &str| all.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    // a 6-row verify still drafts the whole block; single-launch drafter activations stay
    // compiler-placed intermediates rather than persistent tensors
    assert_eq!(dims("next_ids"), Some(vec![8]));
    assert_eq!(dims("D0_ac_base1"), Some(vec![5120, 2]));
    assert_eq!(all_dims("ctx_cat"), Some(vec![5 * 5120, 6]));
    assert_eq!(all_dims("D0_acoef"), Some(vec![1280, 8]));
    assert_eq!(all_dims("blk_scores"), Some(vec![16, 16, 7]));
    assert_eq!(all_dims("D0_Pc"), Some(vec![4096, 32, 8]));
    for interm in ["ctx_cat", "D0_acoef", "blk_scores", "blk_logits", "D0_Pc"] {
        assert_eq!(dims(interm), None, "{interm} should be an intermediate");
    }
    assert_eq!(dims("df_pred"), Some(vec![256, 248320]));
    assert_eq!(dims("rope128_c"), Some(vec![128, 4096 + ROPE_PAD]));
    // a recipe of its own, distinct from the verify-only step of the same shape
    let vf = super::build_spec_step_graph(&spec, 4096, 1, 6, 8, None, &[]);
    assert_ne!(gb.fingerprint("x"), vf.fingerprint("x"));
    assert_eq!(
        gb.fingerprint("x"),
        build_step_graph(&spec, &dc, 4096, 1, 6, 8, &[]).fingerprint("x")
    );
}

#[test]
fn a_ring_bounds_the_context_attention_by_the_window() {
    let spec = target_27b();
    let linear = DFlash2Cfg::from_json(CFG_27B).unwrap();
    let mut dc = linear.clone();
    // a ring holds the window, a prefill tile and the guard, in 128-row blocks, whatever the
    // context; without its kernels, or in a context it does not shorten, the caches stay linear
    for lmax in [8192u64, 262_144] {
        dc.plan_context(lmax, 512, true);
        assert!(dc.ring >= 2048 + 512 + super::dspine::RING_GUARD);
        assert!(dc.ring.is_multiple_of(128));
        assert_eq!(dc.ctx_rows(lmax), dc.ring);
    }
    let ring = dc.ring;
    dc.plan_context(262_144, 512, false);
    assert_eq!((dc.ring, dc.ctx_rows(262_144)), (0, 262_144));
    dc.plan_context(ring, 512, true);
    assert_eq!(dc.ring, 0);
    // a full-attention checkpoint has no window to keep
    let mut full = linear.clone();
    full.window = NO_WINDOW;
    full.plan_context(262_144, 512, true);
    assert_eq!(full.ring, 0);

    dc.plan_context(262_144, 512, true);
    let gb = build_step_graph(&spec, &dc, 262_144, 64, 8, 8, &[]);
    let specs = gb.persistent_tensor_specs();
    let all = gb.all_tensor_specs();
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    let all_dims = |n: &str| all.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    assert_eq!(dims("D0_kcache"), Some(vec![128, ring, 8]));
    assert_eq!(all_dims("D4_sc"), Some(vec![ring, 32, 8]));
    assert_eq!(all_dims("D4_Pc"), Some(vec![ring, 32, 8]));
    assert_eq!(dims("D4_sc"), None);
    assert_eq!(dims("D4_Pc"), None);
    // the rotary tables still reach every position of the context
    assert_eq!(dims("rope128_c"), Some(vec![128, 262_144 + ROPE_PAD]));
    assert_ne!(
        gb.fingerprint("x"),
        build_step_graph(&spec, &linear, 262_144, 64, 8, 8, &[]).fingerprint("x")
    );
    // the words of a context bound: a cold request keeps the load-time value
    assert_eq!(super::dspine::floor_word(0), Ok(-1));
    assert_eq!(super::dspine::floor_word(4096), Ok(4096));
    assert!(super::dspine::floor_word(1 << 40).is_err());
}

#[test]
fn every_weight_of_the_graphs_has_a_packing_rule_name() {
    let spec = target_27b();
    let dc = DFlash2Cfg::from_json(CFG_27B).unwrap();
    let mut names = std::collections::BTreeSet::new();
    for gb in [
        build_step_graph(&spec, &dc, 4096, 1, 8, 8, &[]),
        build_ctx_graph(&spec, &dc, 128, 4096, &[]),
        build_block0_graph(&spec, &dc, 4096, &[]),
    ] {
        for (name, ..) in gb.persistent_tensor_specs() {
            if is_drafter_weight(&name) {
                names.insert(name);
            }
        }
    }
    // 9 global tensors + 17 per layer
    assert_eq!(names.len(), 9 + 17 * 5);
}

/// The FP8 form changes the seven large products of a layer, and what they need is made from the
/// BF16 checkpoint: codes and scales give the matrix back, a site's scale times its inverse is 1.
#[test]
fn fp8_layers_are_made_from_the_bf16_checkpoint() {
    let spec = target_27b();
    let bf16 = DFlash2Cfg::from_json(CFG_27B).unwrap();
    let fp8 = DFlash2Cfg { fp8: true, ..bf16.clone() };
    let [a, b] = [&bf16, &fp8].map(|dc| build_step_graph(&spec, dc, 4096, 1, 8, 8, &[]));
    let count = |g: &GraphBuilder, guid: &str| g.node_io_views().iter().filter(|n| n.guid == guid && !n.name.starts_with('L')).count();
    assert_eq!((count(&a, "fp8_gemm_bf16"), count(&a, "convert_to_fp8_bf16")), (0, 0));
    assert_eq!((count(&b, "fp8_gemm_bf16"), count(&b, "convert_to_fp8_bf16")), (7 * 5, 4 * 5));
    assert_eq!(count(&a, "gemm") - count(&b, "gemm"), 7 * 5);

    struct Held(Vec<u8>);
    impl crate::safetensors::LazyRows for Held {
        fn rows_bf16(&self, _: u64, _: u64, _: &mut [u16]) {
            unreachable!("the tensor is held in memory")
        }
        fn mapped_bytes(&self) -> Option<&[u8]> {
            Some(&self.0)
        }
    }
    // (small layers of the same form)
    let dc = DFlash2Cfg { hidden: 256, intermediate: 512, n_heads: 4, n_kv_heads: 2, ..fp8 };
    let (h, i, qd, kvd) = (dc.hidden, dc.intermediate, dc.q_dim(), dc.kv_dim());
    let mut store = SafetensorsStore::empty();
    for (name, shape) in [
        ("input_layernorm.weight", vec![h]), ("post_attention_layernorm.weight", vec![h]),
        ("attention_conv.base_kernel", vec![2, 2, h]), ("mlp_conv.base_kernel", vec![2, 2, h]),
        ("self_attn.q_proj.weight", vec![qd, h]), ("self_attn.k_proj.weight", vec![kvd, h]), ("self_attn.v_proj.weight", vec![kvd, h]),
        ("self_attn.o_proj.weight", vec![h, qd]), ("mlp.gate_proj.weight", vec![i, h]), ("mlp.up_proj.weight", vec![i, h]), ("mlp.down_proj.weight", vec![h, i]),
    ] {
        let n = shape.iter().product::<u64>();
        // powers of two, which FP8 holds as they are
        let data = (0..n).flat_map(|x| crate::fp8::f32_to_bf16_rne([1.0, -0.5, 0.25, -0.125, 0.5][(x * 7 % 5) as usize]).to_le_bytes()).collect();
        store.add_lazy(format!("layers.0.{name}"), "BF16".into(), shape, std::sync::Arc::new(Held(data)));
    }
    let d = DFlash2::for_test_store(dc, store);
    let f32s = |b: &[u8]| b.as_chunks::<4>().0.iter().map(|&x| f32::from_le_bytes(x)).collect::<Vec<_>>();
    for site in FP8_SITES {
        let [cs, sa] = ["cs", "sa"].map(|way| f32s(&d.pack(&format!("ds_D0_{site}_{way}"), 4096).unwrap()));
        assert!(cs.len() == 1 && cs[0] * sa[0] == 1.0 && cs[0].log2().fract() == 0.0, "{site}: {cs:?} {sa:?}");
    }
    for (w, k) in [("W_q", h), ("W_k", h), ("W_v", h), ("W_o", qd), ("W_gate", h), ("W_up", h), ("W_down", i)] {
        let [bf16, codes, scales] = ["", "_f8", "_f8s"].map(|form| d.pack(&format!("D0_{w}{form}"), 4096).unwrap());
        let scales = f32s(&scales);
        assert_eq!((codes.len() * 2, scales.len() as u64), (bf16.len(), codes.len() as u64 / k), "{w}");
        for (at, (code, x)) in codes.iter().zip(bf16.as_chunks::<2>().0).enumerate() {
            let x = crate::fp8::bf16_to_f32(u16::from_le_bytes(*x));
            assert_eq!(crate::fp8::e4m3_to_f32(*code) * scales[at / k as usize], x, "{w} {at}");
        }
    }
    for stranger in ["ds_D0_xin_cs", "ds_D0_hc", "D0_W_ac_f8", "ds_D9_hc_cs"] {
        assert!(d.pack(stranger, 4096).is_err(), "{stranger}");
    }
}

#[test]
fn lookup_rows_follow_the_block() {
    let spec = target_27b();
    let mut dc = DFlash2Cfg::from_json(CFG_27B).unwrap();
    let step = |dc: &DFlash2Cfg, t: u64, s: bool| build_step_graph_as(&spec, dc, 4096, 1, t, 16, &[], s);
    let plain = step(&dc, 8, false);
    dc.lookup = crate::engine::shared::spec::lookup::LookupOpts { rows: 8, cap: 16 };
    assert_eq!(dc.step_ids(), dc.block + 8);
    // (a one-row step runs the drafter and the tail as well: `ds_chain_left`)
    for (t, s) in [(1, false), (8, false), (16, false), (16, true)] {
        let gb = step(&dc, t, s);
        let specs = gb.persistent_tensor_specs();

        let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
        assert_eq!(dims(super::dspine::LOOKUP_CHAIN), Some(vec![dc.block]));
        assert_eq!(dims("next_ids"), Some(vec![dc.block + 8]));
        assert_eq!(dims(super::dspine::LOOKUP_HIST_OUT), Some(vec![4096]));
        let tail = gb
            .node_io_views()
            .iter()
            .filter(|n| n.guid == "gaudium_pld_tailx")
            .count();
        assert_eq!(tail, 1);
        assert!(!gb.node_io_views().iter().any(|n| n.guid == "gaudium_pld_tail"));
    }
    dc.lookup = Default::default();
    assert_eq!(step(&dc, 8, false).fingerprint("x"), plain.fingerprint("x"));
}

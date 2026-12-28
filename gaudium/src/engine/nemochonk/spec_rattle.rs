//! Rattle bridge for NemoChonk `params.json` parsing & validation (`gaudium_rattle::nemochonk_spec`).
//!
//! Keeps Rattle glue isolated from the main 4.7 k-line `spec.rs` geometry & tensor catalog.
use super::*;
use crate::model_spec::MAX_LAYERS;
use gaudium_base::both::SameBits;
use gaudium_rattle::nemochonk_spec::{self as rt, NcBlock, NcDsa};

/// Dual-mode comparison wrapper for parsed NemoChonk `params.json` results.
pub(super) struct Answer(pub(super) Result<ParsedParams, SpecError>);

fn f64_same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn opt_f64_same(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => f64_same(x, y),
        (None, None) => true,
        _ => false,
    }
}

fn dsa_same(a: &DsaConfig, b: &DsaConfig) -> bool {
    a.topk == b.topk
        && a.n_heads == b.n_heads
        && a.head_dim == b.head_dim
        && f64_same(a.norm_eps, b.norm_eps)
        && a.fp8_indexer == b.fp8_indexer
        && a.fp8_kv_cache == b.fp8_kv_cache
        && a.sharing == b.sharing
}

impl SameBits for Answer {
    fn same_bits(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Err(a), Err(b)) => a == b,
            (Ok(a), Ok(b)) => {
                a.dim == b.dim
                    && a.n_sublayers == b.n_sublayers
                    && a.head_dim == b.head_dim
                    && a.hidden_dim == b.hidden_dim
                    && a.n_heads == b.n_heads
                    && a.n_kv_heads == b.n_kv_heads
                    && f64_same(a.rope_theta, b.rope_theta)
                    && f64_same(a.norm_eps, b.norm_eps)
                    && a.vocab_size == b.vocab_size
                    && a.max_position_embeddings == b.max_position_embeddings
                    && f64_same(a.squared_relu_tanh_clamp_scale, b.squared_relu_tanh_clamp_scale)
                    && a.unemb_logits_in_fp32 == b.unemb_logits_in_fp32
                    && a.hybrid_layer_pattern == b.hybrid_layer_pattern
                    && a.gdp.n_qk_heads == b.gdp.n_qk_heads
                    && a.gdp.n_v_heads == b.gdp.n_v_heads
                    && a.gdp.qk_head_dim == b.gdp.qk_head_dim
                    && a.gdp.v_head_dim == b.gdp.v_head_dim
                    && a.gdp.conv_kernel_size == b.gdp.conv_kernel_size
                    && a.gdp.num_householder == b.gdp.num_householder
                    && opt_f64_same(a.gdp.decay_lower_bound, b.gdp.decay_lower_bound)
                    && dsa_same(&a.dsa, &b.dsa)
                    && a.moe.num_experts == b.moe.num_experts
                    && a.moe.num_experts_per_tok == b.moe.num_experts_per_tok
                    && a.moe.num_shared_experts == b.moe.num_shared_experts
                    && a.moe.expert_hidden_dim == b.moe.expert_hidden_dim
                    && a.moe.expert_latent_dim == b.moe.expert_latent_dim
                    && f64_same(a.moe.routed_scale, b.moe.routed_scale)
                    && a.moe.router_bias_space == b.moe.router_bias_space
                    && a.wide_residual.num_residuals == b.wide_residual.num_residuals
                    && a.wide_residual.wide_embedding == b.wide_residual.wide_embedding
                    && f64_same(a.wide_residual.write_init_scale, b.wide_residual.write_init_scale)
                    && f64_same(a.wide_residual.retention_init, b.wide_residual.retention_init)
                    && f64_same(a.wide_residual.max_forget, b.wide_residual.max_forget)
                    && a.quantization == b.quantization
                    && match (&a.vision, &b.vision) {
                        (None, None) => true,
                        (Some(x), Some(y)) => x == y && f64_same(x.rope_theta, y.rope_theta),
                        _ => false,
                    }
                    && match (&a.mtp, &b.mtp) {
                        (None, None) => true,
                        (Some(x), Some(y)) => {
                            x.n_layers == y.n_layers
                                && x.depth == y.depth
                                && x.is_moe == y.is_moe
                                && x.shortcut_moe == y.shortcut_moe
                                && dsa_same(&x.dsa, &y.dsa)
                        }
                        _ => false,
                    }
                    && a.raw_blocks.len() == b.raw_blocks.len()
                    && a.raw_blocks.iter().zip(&b.raw_blocks).all(|(x, y)| {
                        x.block_idx == y.block_idx
                            && x.mixer_sublayer_idx == y.mixer_sublayer_idx
                            && x.ffn_sublayer_idx == y.ffn_sublayer_idx
                            && x.mixer == y.mixer
                            && x.ffn == y.ffn
                            && x.dsa_sharing == y.dsa_sharing
                            && x.indexer_source_block == y.indexer_source_block
                    })
            }
            _ => false,
        }
    }
}

fn sharing_of(code: u8) -> DsaSharing {
    match code {
        1 => DsaSharing::Full,
        2 => DsaSharing::Shared,
        _ => DsaSharing::Off,
    }
}

fn dsa_of(d: NcDsa, sharing: Option<Vec<u8>>) -> DsaConfig {
    DsaConfig {
        topk: d.topk,
        n_heads: d.n_heads,
        head_dim: d.head_dim,
        norm_eps: d.norm_eps,
        fp8_indexer: d.fp8_indexer,
        fp8_kv_cache: d.fp8_kv_cache,
        sharing: sharing.map(|v| v.into_iter().map(sharing_of).collect()),
    }
}

fn block_of(b: NcBlock) -> RawBlock {
    RawBlock {
        block_idx: b.block_idx,
        mixer_sublayer_idx: b.mixer_sublayer_idx,
        ffn_sublayer_idx: b.has_ffn_sublayer.then_some(b.ffn_sublayer_idx),
        mixer: if b.mixer == 0 { RawMixer::Gdp } else { RawMixer::SparseMqa },
        ffn: match b.ffn {
            1 => RawFfn::Dense,
            2 => RawFfn::ShortcutMoe,
            _ => RawFfn::None,
        },
        dsa_sharing: sharing_of(b.dsa_sharing),
        indexer_source_block: b.has_indexer_source.then_some(b.indexer_source_block),
    }
}

/// Parses and validates `params.json` in Rattle against [`MAX_LAYERS`].
pub(super) fn parse_params(params_json: &str) -> Result<ParsedParams, SpecError> {
    let p = rt::parse_params(params_json, MAX_LAYERS).map_err(SpecError)?;
    let gdp = GdpConfig {
        n_qk_heads: p.gdp.n_qk_heads,
        n_v_heads: p.gdp.n_v_heads,
        qk_head_dim: p.gdp.qk_head_dim,
        v_head_dim: p.gdp.v_head_dim,
        conv_kernel_size: p.gdp.conv_kernel_size,
        num_householder: p.gdp.num_householder,
        decay_lower_bound: p.gdp.has_decay_lower_bound.then_some(p.gdp.decay_lower_bound),
    };
    let dsa = dsa_of(p.dsa, p.dsa_sharing);
    let moe = MoeConfig {
        num_experts: p.moe.num_experts,
        num_experts_per_tok: p.moe.num_experts_per_tok,
        num_shared_experts: p.moe.num_shared_experts,
        expert_hidden_dim: p.moe.expert_hidden_dim,
        expert_latent_dim: p.moe.expert_latent_dim,
        routed_scale: p.moe.routed_scale,
        expert_latent_rms_norm: true,
        shortcut_moe_pos1: true,
        use_load_balancing_bias: true,
        router_bias_space: if p.moe.router_bias_space == 0 {
            RouterBiasSpace::Score
        } else {
            RouterBiasSpace::Logit
        },
    };
    let wide_residual = WideResidualConfig {
        num_residuals: p.wide_residual.num_residuals,
        wide_embedding: false,
        write_init_scale: p.wide_residual.write_init_scale,
        retention_init: p.wide_residual.retention_init,
        max_forget: p.wide_residual.max_forget,
    };
    let quantization = p.quantization.map(|q| QuantizationConfig {
        block_size_out: 1,
        block_size_in: 32,
        use_ue8m0_for_qscales: true,
        quantize_attn_projections: q.quantize_attn_projections,
        quantize_indexer_q_projection: q.quantize_indexer_q_projection,
    });
    let vision = p.vision.map(|v| VisionConfig {
        image_token_id: v.image_token_id,
        image_break_token_id: v.image_break_token_id,
        image_end_token_id: v.image_end_token_id,
        hidden_size: v.hidden_size,
        intermediate_size: v.intermediate_size,
        num_hidden_layers: v.num_hidden_layers,
        num_attention_heads: v.num_attention_heads,
        num_channels: 3,
        image_size: v.image_size,
        max_image_size: v.max_image_size,
        patch_size: v.patch_size,
        spatial_merge_size: v.spatial_merge_size,
        rope_theta: v.rope_theta,
        add_pre_mm_projector_layer_norm: true,
        adapter_bias: false,
        projector_gelu_tanh_approximate: true,
    });
    let mtp = p.mtp.map(|m| MtpConfig {
        n_layers: m.n_layers,
        depth: m.depth,
        is_moe: true,
        shortcut_moe: m.shortcut_moe,
        dsa: dsa_of(m.dsa, None),
    });
    let raw_blocks = p.blocks.into_iter().map(block_of).collect();
    Ok(ParsedParams {
        dim: p.dim,
        n_sublayers: p.n_sublayers,
        head_dim: p.head_dim,
        hidden_dim: p.hidden_dim,
        n_heads: p.n_heads,
        n_kv_heads: p.n_kv_heads,
        rope_theta: p.rope_theta,
        norm_eps: p.norm_eps,
        vocab_size: p.vocab_size,
        max_position_embeddings: p.max_position_embeddings,
        squared_relu_tanh_clamp_scale: p.squared_relu_tanh_clamp_scale,
        unemb_logits_in_fp32: p.unemb_logits_in_fp32,
        hybrid_layer_pattern: p.hybrid_layer_pattern,
        gdp,
        dsa,
        moe,
        wide_residual,
        quantization,
        vision,
        mtp,
        raw_blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::spec::tests::{FLASH_PARAMS, MINI_SCALED_PARAMS, NANO_PARAMS};
    use gaudium_base::both::{compare, race, Dice, Part};

    fn cmp(json: &str) {
        let (_, same) = compare(
            Part::ModelText,
            json.len(),
            || Answer(parse_params_in_rust(json)),
            || Answer(parse_params(json)),
        );
        assert!(same, "Rust and Rattle differed on params.json ({} bytes)", json.len());
    }

    #[test]
    fn trunk_vision_and_mtp_layers_are_bounded_in_both_modes() {
        let over = MAX_LAYERS + 1;
        let trunk_cases = [
            MINI_SCALED_PARAMS.replacen("\"n_layers\": 7,", "\"n_layers\": 0,", 1),
            MINI_SCALED_PARAMS.replacen("\"n_layers\": 7,", &format!("\"n_layers\": {over},"), 1),
            MINI_SCALED_PARAMS.replacen("\"n_layers\": 7,", &format!("\"n_layers\": {},", u64::MAX), 1),
            MINI_SCALED_PARAMS.replacen("\"n_layers\": 7,", "\"n_layers\": -1,", 1),
            MINI_SCALED_PARAMS.replacen("\"n_layers\": 7,", "\"n_layers\": \"7\",", 1),
            MINI_SCALED_PARAMS.replacen("\"n_layers\": 7,", "\"n_layers\": 7.5,", 1),
            // Exact MAX_LAYERS bound on trunk (will fail on pattern len, proving trunk passed check_layers).
            MINI_SCALED_PARAMS.replacen("\"n_layers\": 7,", &format!("\"n_layers\": {MAX_LAYERS},"), 1),
            // Vision encoder layer count bounds.
            MINI_SCALED_PARAMS.replace("\"num_hidden_layers\": 2,", "\"num_hidden_layers\": 0,"),
            MINI_SCALED_PARAMS.replace("\"num_hidden_layers\": 2,", &format!("\"num_hidden_layers\": {MAX_LAYERS},")),
            MINI_SCALED_PARAMS.replace("\"num_hidden_layers\": 2,", &format!("\"num_hidden_layers\": {over},")),
            MINI_SCALED_PARAMS.replace("\"num_hidden_layers\": 2,", &format!("\"num_hidden_layers\": {},", u64::MAX)),
            // MTP layer count bounds.
            MINI_SCALED_PARAMS.replace("\"n_layers\": 1,", "\"n_layers\": 0,"),
            MINI_SCALED_PARAMS.replace("\"n_layers\": 1,", &format!("\"n_layers\": {MAX_LAYERS},")),
            MINI_SCALED_PARAMS.replace("\"n_layers\": 1,", &format!("\"n_layers\": {over},")),
            MINI_SCALED_PARAMS.replace("\"n_layers\": 1,", &format!("\"n_layers\": {},", u64::MAX)),
        ];
        for (i, c) in trunk_cases.iter().enumerate() {
            cmp(c);
            if matches!(i, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 9 | 10 | 11 | 13 | 14) {
                assert!(parse_params(c).is_err(), "case {i} must be rejected");
            }
        }
        // Oversized trunk layers explicitly report MAX_LAYERS.
        let err = parse_params(&trunk_cases[1]).unwrap_err().to_string();
        assert!(err.contains("at most") && err.contains("n_layers"), "{err}");
    }

    #[test]
    fn fuzz_nemochonk_params_differential() {
        let mut d = Dice(0x4e45_4d4f_5234_0001);
        let bases = [NANO_PARAMS, FLASH_PARAMS, MINI_SCALED_PARAMS];
        let mut count = 0usize;

        // 1. 250 targeted structural/numeric/layer/pattern/key mutations across Nano/Flash/Mini.
        let mutations: &[(&str, &str)] = &[
            ("\"n_layers\": 7,", "\"n_layers\": 65537,"),
            ("\"n_layers\": 72,", "\"n_layers\": 65537,"),
            ("\"n_layers\": 7,", "\"n_layers\": 0,"),
            ("\"num_hidden_layers\": 2,", "\"num_hidden_layers\": 65537,"),
            ("\"num_hidden_layers\": 30,", "\"num_hidden_layers\": 999999999,"),
            ("\"n_layers\": 1,", "\"n_layers\": 65537,"),
            ("\"n_layers\": 1,", "\"n_layers\": 18446744073709551615,"),
            ("\"dim\": 256,", "\"dim\": 256, \"dim\": 256,"),
            ("\"dim\": 256,", "\"dim\": 256, \"extra_unknown\": [1, 2],"),
            ("\"dim\": 256,", "\"dim\": 0,"),
            ("\"head_dim\": 256,", "\"head_dim\": 100,"),
            ("\"n_kv_heads\": 1,", "\"n_kv_heads\": 2,"),
            ("\"rope_theta\": 10000.0,", "\"rope_theta\": -1.0,"),
            ("\"norm_eps\": 1e-05,", "\"norm_eps\": 0.0,"),
            ("\"tied_embeddings\": false,", "\"tied_embeddings\": true,"),
            ("\"ragged_attention\": null,", "\"ragged_attention\": {\"a\": [1, true, \"x\"]},"),
            ("\"nope\": \"nope\",", "\"nope\": \"rope\","),
            ("\"ffn_type\": \"squared_relu\",", "\"ffn_type\": \"gelu\","),
            ("\"router_bias_space\": \"score\"", "\"router_bias_space\": \"logit\""),
            ("\"router_bias_space\": \"score\"", "\"router_bias_space\": \"other\""),
            ("\"num_experts_per_tok\": 2,", "\"num_experts_per_tok\": 99,"),
            ("\"expert_latent_dim\": 64,", "\"expert_latent_dim\": 33,"),
            ("\"expert_hidden_dim\": 128,", "\"expert_hidden_dim\": 31,"),
            ("\"conv_kernel_size\": 4,", "\"conv_kernel_size\": 1,"),
            ("\"lower_bound\": null", "\"lower_bound\": -0.25"),
            ("\"lower_bound\": null", "\"lower_bound\": 0.25"),
            ("\"lower_bound\": null", "\"lower_bound\": \"bad\""),
            ("\"init\": 0.9,", "\"init\": 1.0,"),
            ("\"init\": 0.9,", "\"init\": 0.0,"),
            ("\"max_forget\": 0.5", "\"max_forget\": 1.5"),
            ("\"max_forget\": 0.5", "\"max_forget\": 0.0"),
            ("\"image_token_id\": 10,", "\"image_token_id\": 4294967296,"),
            ("\"patch_size\": 14,", "\"patch_size\": 9223372036854775808,"),
            ("\"max_image_size\": 56,", "\"max_image_size\": 28,"),
            ("\"hidden_size\": 128,", "\"hidden_size\": 127,"),
            ("\"shortcut_moe\": true,", "\"shortcut_moe\": null,"),
            ("\"shortcut_moe\": true,", "\"shortcut_moe\": 1,"),
            ("\"sharing\": \"off,off,off,full,off,off,off\",", "\"sharing\": \"off, off, off, full, off, off, off\","),
            ("\"sharing\": \"off,off,off,full,off,off,off\",", "\"sharing\": \"off,bad,off,full,off,off,off\","),
            ("\"sharing\": \"off,off,off,full,off,off,off\",", "\"sharing\": \"off,off\","),
            ("\"sharing\": \"off,off,off,full,off,off,off\",", "\"sharing\": null,"),
            ("\"sharing\": \"off,off,off,full,off,off,off\",", "\"sharing\": 42,"),
            ("\"hybrid_layer_pattern\": \"M-M*EME\",", "\"hybrid_layer_pattern\": \"M-M*EMé\","),
            ("\"hybrid_layer_pattern\": \"M-M*EME\",", "\"hybrid_layer_pattern\": \"M-M*EM🚀\","),
            ("\"hybrid_layer_pattern\": \"M-M*EME\",", "\"hybrid_layer_pattern\": \"\","),
            ("\"hybrid_layer_pattern\": \"M-M*EME\",", "\"hybrid_layer_pattern\": \"M--*EME\","),
            ("\"hybrid_layer_pattern\": \"M-M*EME\",", "\"hybrid_layer_pattern\": \"E-M*EME\","),
            ("\"PackMxfp4RoutedExperts\": true", "\"PackMxfp4RoutedExperts\": false"),
            ("\"qformat_act\": \"fp8_e4m3\",", "\"qformat_act\": \"bf16\","),
            ("\"n_qk_heads\": 4,", "\"n_qk_heads\": 8,"),
        ];
        for i in 0..250 {
            let base = bases[i % bases.len()];
            let (from, to) = mutations[d.below(mutations.len())];
            let mut s = base.replacen(from, to, 1);
            if d.below(3) == 0 {
                let (from2, to2) = mutations[d.below(mutations.len())];
                s = s.replacen(from2, to2, 1);
            }
            cmp(&s);
            count += 1;
        }

        // 2. 200 truncated prefixes & spliced malformed JSON slices.
        for i in 0..200 {
            let base = bases[i % bases.len()];
            let cut = d.below(base.len() + 1);
            let mut valid_cut = cut;
            while valid_cut > 0 && !base.is_char_boundary(valid_cut) {
                valid_cut -= 1;
            }
            let prefix = &base[..valid_cut];
            let s = match d.below(4) {
                0 => prefix.to_string(),
                1 => format!("{prefix}}}]"),
                2 => format!("{prefix}\"\\u00"),
                _ => format!("{prefix}, \"trailing\": 1e999}}"),
            };
            cmp(&s);
            count += 1;
        }

        // 3. 150 deeply nested JSON inputs (including nested values inside `ragged_attention` null-check).
        for i in 0..150 {
            let depth = 1 + d.below(48);
            let s = match i % 3 {
                0 => format!("{}{}", "[".repeat(depth), "]".repeat(depth)),
                1 => format!("{}\"x\":1{}", "{\"a\":".repeat(depth), "}".repeat(depth)),
                _ => {
                    let nest = format!("{}0{}", "[".repeat(depth.min(24)), "]".repeat(depth.min(24)));
                    MINI_SCALED_PARAMS.replacen("\"ragged_attention\": null,", &format!("\"ragged_attention\": {nest},"), 1)
                }
            };
            cmp(&s);
            count += 1;
        }

        // 4. 200 random/malformed JSON-ish strings with unicode and escapes.
        let tokens = [
            "{", "}", "[", "]", ":", ",", "\"\"", "\"dim\"", "\"n_layers\"", "\"é\"", "\"🚀\"",
            "null", "true", "false", "0", "-1", "65537", "1e309", "1e-400", "99999999999999999999",
            "\"\\n\\t\\b\\f\\\"\\\\\"", "\"\\u0000\\u001f\"", "   ", "\n",
        ];
        for _ in 0..200 {
            let n = 1 + d.below(18);
            let mut s = String::new();
            for _ in 0..n {
                s.push_str(tokens[d.below(tokens.len())]);
            }
            cmp(&s);
            count += 1;
        }

        assert_eq!(count, 800);
    }

    #[test]
    fn invalid_utf8_boundaries_direct_ffi_never_panic() {
        let mut d = Dice(0x5554_4638_4e43_0002);
        let bad_seqs: &[&[u8]] = &[
            &[0x80],
            &[0xff, 0xfe],
            &[0xc0, 0xaf],
            &[0xc2],
            &[0xe0, 0x80, 0xaf],
            &[0xed, 0xa0, 0x80],
            &[0xf0, 0x90, 0x80],
            &[0xf4, 0x90, 0x80, 0x80],
            b"{\"dim\": \"bad\xffutf8\"}",
            b"{\"n_layers\": 1, \"hybrid_layer_pattern\": \"\xc3\"}",
        ];
        let mut count = 0usize;
        for i in 0..200 {
            let mut raw = Vec::new();
            match i % 4 {
                0 => {
                    let b = bad_seqs[i % bad_seqs.len()];
                    raw.extend_from_slice(b);
                }
                1 => {
                    // Inject invalid UTF-8 inside a valid params.json copy at a random byte offset.
                    let base = MINI_SCALED_PARAMS.as_bytes();
                    let at = d.below(base.len());
                    raw.extend_from_slice(&base[..at]);
                    raw.extend_from_slice(bad_seqs[d.below(bad_seqs.len())]);
                    raw.extend_from_slice(&base[at..]);
                }
                2 => {
                    // Invalid UTF-8 inside `dsa.sharing` or `hybrid_layer_pattern` string values.
                    let key = if i % 8 == 2 { "\"M-M*EME\"" } else { "\"off,off,off,full,off,off,off\"" };
                    let at = MINI_SCALED_PARAMS.find(key).unwrap() + 2;
                    let base = MINI_SCALED_PARAMS.as_bytes();
                    raw.extend_from_slice(&base[..at]);
                    raw.extend_from_slice(bad_seqs[d.below(bad_seqs.len())]);
                    raw.extend_from_slice(&base[at..]);
                }
                _ => {
                    let len = 1 + d.below(96);
                    raw = d.bytes(len);
                }
            }
            let res = rt::parse_params_bytes(&raw, MAX_LAYERS);
            assert!(res.is_err(), "invalid UTF-8/raw fuzz case {i} unexpectedly parsed Ok");
            count += 1;
        }
        assert_eq!(count, 200);
    }

    #[test]
    #[ignore = "release speed comparison: run with --release -- --ignored --nocapture"]
    fn bench_nemochonk_params_speed() {
        for (name, json) in [
            ("nemochonk nano params.json", NANO_PARAMS),
            ("nemochonk flash params.json", FLASH_PARAMS),
            ("nemochonk mini params.json", MINI_SCALED_PARAMS),
        ] {
            race(
                name,
                json.len(),
                || { let _ = std::hint::black_box(parse_params_in_rust(json)).unwrap(); },
                || { let _ = std::hint::black_box(parse_params(json)).unwrap(); },
            );
        }
    }
}

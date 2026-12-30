//! [kv8] FP8 K/V caches of the trunk's attention (`--kv-cache fp8`).
//!
//! What changes against the BF16 graphs, layer by layer (the rules are `gaudium/decisions/src/kv_cache.rs`,
//! the table's layout and sources `core/kv_cache.rs`):
//! - the q block, the K / V caches and the softmax's P are `fp8_143`, so the QK and PV GEMMs run
//!   on FP8 operands with FP32 accumulation (raw sums: the kernels apply the scales);
//! - `attn_prep` and `attn_softmax_chunk` take the layer's scale table `L<l>_kv8` as one more,
//!   last, input (the glue picks their `-DKV8` builds from the FP8 tensors);
//! - the V projection's rows are stored in the FP8 V byte order (`kv_wv_row`), so the PV GEMM
//!   gives the attention output in the channel order the BF16 path has: everything after it is
//!   unchanged.
//!
//! Only the trunk's caches follow `--kv-cache` (`kv_layer_dtype`): an MTP head's cache and the
//! drafters' context caches stay BF16. The dtype is a property of each cache tensor, so a plan
//! that lays caches out per lane allocates either kind from the same graph shapes.

use super::*;
use crate::graph::{DataType as SynDataType, GraphBuilder};
use crate::core::kv_cache::{
    Kv8Layer, KV8_TABLE_LEN,
};
use crate::decisions::{
    kv_is_fp8, kv_is_k8v4, kv_layer_dtype, kv_uses_fp8_qk, KvDtype,
};

/// Layer suffix of a scale table: `L<l>_kv8` (the prefill's generic `L_kv8`).
pub const KV8_SUFFIX: &str = "kv8";

/// The draft-tree verify's builds.
pub const KV8_TREE_ELFS: &[&str] = &["GAUDIUM_APREPT8_ELF", "GAUDIUM_ASOFTCT8_ELF"];

pub fn is_kv8_suffix(suffix: &str) -> bool {
    suffix == KV8_SUFFIX
}

/// A trunk layer prefix: `L<l>_`, or the prefill's generic `L_` (the layers whose graphs have the
/// FP8 attention kernels and a scale table).
fn is_trunk_prefix(lpfx: &str) -> bool {
    lpfx.strip_prefix('L')
        .and_then(|r| r.strip_suffix('_'))
        .is_some_and(|d| d.bytes().all(|c| c.is_ascii_digit()))
}

/// The dtype of the cache of the attention layer of prefix `lpfx` (`kv_layer_dtype`): what its
/// graph builds and what its packer and copies assume, from one place.
pub fn cache_dtype(spec: &ModelSpec, lpfx: &str) -> KvDtype {
    kv_layer_dtype(is_trunk_prefix(lpfx), spec.kv_dtype)
}

/// The dtype of the trunk's caches.
pub fn trunk_dtype(spec: &ModelSpec) -> KvDtype {
    cache_dtype(spec, "L_")
}

/// The cache dtype of one attention layer and the tensors its graph needs for it.
#[derive(Debug, Clone, Copy)]
pub struct AttnKv {
    /// Verified cache dtype (`KvBf16`, `KvFp8`, or `KvK8v4`).
    pub dtype: KvDtype,
    /// Element type of the q block and the K cache (`fp8_143` for `fp8` and `k8v4`, else `bf16`).
    pub dt: SynDataType,
    /// Element type of the V cache (`u8` packed nibbles for `k8v4`, `fp8_143` for `fp8`, else `bf16`).
    pub v_dt: SynDataType,
    /// Element type of softmax probabilities `P` (`fp8_143` for `fp8`, `bf16` for `bf16` and `k8v4`).
    pub p_dt: SynDataType,
    /// The layer's scale table (`fp8` and `k8v4`): the last input of `attn_prep` and of the softmax.
    pub kv8: Option<TensorId>,
}

impl AttnKv {
    /// The attention layer of prefix `lpfx` in `spec`'s graphs.
    pub fn of(gb: &mut GraphBuilder, spec: &ModelSpec, lpfx: &str) -> Self {
        let d = cache_dtype(spec, lpfx);
        let kv8 = if kv_uses_fp8_qk(d) {
            Some(gb.get_or_add_persistent_tensor(
                format!("{lpfx}{KV8_SUFFIX}"),
                SynDataType::Float,
                &[KV8_TABLE_LEN],
            ))
        } else {
            None
        };
        if kv_is_k8v4(d) {
            Self {
                dtype: d,
                dt: SynDataType::Fp8_143,
                v_dt: SynDataType::Uint8,
                p_dt: SynDataType::Bf16,
                kv8,
            }
        } else if kv_is_fp8(d) {
            Self {
                dtype: d,
                dt: SynDataType::Fp8_143,
                v_dt: SynDataType::Fp8_143,
                p_dt: SynDataType::Fp8_143,
                kv8,
            }
        } else {
            Self {
                dtype: d,
                dt: SynDataType::Bf16,
                v_dt: SynDataType::Bf16,
                p_dt: SynDataType::Bf16,
                kv8: None,
            }
        }
    }

    pub fn is_k8v4(&self) -> bool {
        kv_is_k8v4(self.dtype)
    }

    /// Inner dimension of `vcache`: packed nibbles (`dh / 2`) for `k8v4`, else `dh`.
    pub fn v_dim0(&self, dh: u64) -> u64 {
        if self.is_k8v4() {
            crate::decisions::kv_v_code_row_bytes(1, dh, self.dtype)
        } else {
            dh
        }
    }

    /// Number of BF16 half-scale entries per row of `vscale` for `k8v4` (4 for 256-dim / group 64).
    pub fn v_scale_dim0(&self, dh: u64) -> u64 {
        crate::core::kv_cache::v_scale_row_bytes(1, dh, self.dtype)
            / crate::core::kv_cache::K8V4_SCALE_BYTES
    }

    /// Combine kernel GUID (`gaudium_attn_combine_k8v4` applies inverse Rademacher + FWHT256).
    pub fn combine_guid(&self, default_guid: &'static str) -> &'static str {
        if self.is_k8v4() {
            "gaudium_attn_combine_k8v4"
        } else {
            default_guid
        }
    }

    /// `ins` with the scale table appended (FP8 and `k8v4` layers).
    pub fn inputs(&self, ins: &[TensorId]) -> Vec<TensorId> {
        let mut v = ins.to_vec();
        v.extend(self.kv8);
        v
    }
}

fn max_abs_f32_bytes(b: &[u8]) -> f32 {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).abs())
        .fold(0.0f32, f32::max)
}

/// The device bytes of layer `l`'s scale table (`L<l>_kv8`), from the layer's norm weights (`qn_w` / `kn_w`, as
/// packed for the kernels). The products of the Direct engines read keys and queries at exponent bias 3
/// ([`Kv8Layer::new_rows`]), and the values take no scale. `gain`: what the positions multiply a rotated pair of q
/// and k by (a plain rotation keeps its length: 1).
pub fn table_bytes_rows(spec: &ModelSpec, l: usize, qn_w: &[u8], kn_w: &[u8], gain: f32) -> Result<Vec<u8>, String> {
    let layer = Kv8Layer::new_rows(max_abs_f32_bytes(qn_w) * gain, max_abs_f32_bytes(kn_w) * gain, spec.head_dim)
        .map_err(|e| format!("FP8 K/V scale table, layer {l}: {e}"))?;
    Ok(layer.table_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{DataType as SynDataType, GraphBuilder};
    use crate::decisions::{kv_batch_off, kv_tile_rows};

    fn spec_27b(kv: KvDtype) -> ModelSpec {
        let cfg = r#"{
          "architectures": ["Qwen3_5ForConditionalGeneration"],
          "model_type": "qwen3_5",
          "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 48,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}
          }
        }"#;
        let mut s = ModelSpec::from_config_json(cfg).unwrap();
        s.kv_dtype = kv;
        s
    }

    fn tensor(gb: &GraphBuilder, name: &str) -> Option<(SynDataType, Vec<u64>, u64)> {
        gb.persistent_tensor_specs()
            .into_iter()
            .find(|t| t.0 == name)
            .map(|t| (t.1, t.2, t.3))
    }

    fn node_inputs(gb: &GraphBuilder, name: &str) -> Vec<String> {
        gb.node_io_views()
            .into_iter()
            .find(|n| n.name == name)
            .map(|n| n.inputs.iter().map(|t| t.name.to_string()).collect())
            .unwrap_or_default()
    }

    /// The decode step and the chain verify: FP8 q / caches / P, the table as the last input of
    /// the prep and of the softmax, half the cache bytes; the DeltaNet layers are untouched.
    #[test]
    fn step_graphs_carry_fp8_caches_and_their_tables() {
        let (b, f) = (spec_27b(KvDtype::KvBf16), spec_27b(KvDtype::KvFp8));
        for (gb16, gb8) in [
            (
                build_decode_step_graph(&b, 8192, 2, &[]),
                build_decode_step_graph(&f, 8192, 2, &[]),
            ),
            (
                spec::build_spec_step_graph(&b, 8192, 2, 8, 8, None, &[]),
                spec::build_spec_step_graph(&f, 8192, 2, 8, 8, None, &[]),
            ),
        ] {
            let (dt, dims, bytes) = tensor(&gb8, "L3_kcache").unwrap();
            assert_eq!((dt, dims), (SynDataType::Fp8_143, vec![256, KV_CHUNK, 8]));
            assert_eq!(bytes * 2, tensor(&gb16, "L3_kcache").unwrap().2);
            assert_eq!(tensor(&gb8, "L3_vcache").unwrap().0, SynDataType::Fp8_143);
            assert_eq!(tensor(&gb8, "L3_qb").unwrap().0, SynDataType::Fp8_143);
            let p8_bytes = gb8
                .node_io_views()
                .into_iter()
                .find(|n| n.name == "L3_softmax")
                .and_then(|n| n.outputs.iter().find(|t| t.name == "L3_P").map(|t| t.bytes))
                .unwrap();
            let p16_bytes = gb16
                .node_io_views()
                .into_iter()
                .find(|n| n.name == "L3_softmax")
                .and_then(|n| n.outputs.iter().find(|t| t.name == "L3_P").map(|t| t.bytes))
                .unwrap();
            assert_eq!(p8_bytes * 2, p16_bytes);
            assert_eq!(
                tensor(&gb8, "L3_kv8").unwrap(),
                (SynDataType::Float, vec![KV8_TABLE_LEN], KV8_TABLE_LEN * 4)
            );
            assert!(tensor(&gb16, "L3_kv8").is_none());
            assert!(tensor(&gb8, "L0_kv8").is_none(), "a DeltaNet layer has no K/V table");
            let prep = node_inputs(&gb8, "L3_attn_prep");
            assert_eq!(prep.len(), 9);
            assert_eq!(prep.last().map(String::as_str), Some("L3_kv8"));
            let soft = node_inputs(&gb8, "L3_softmax");
            assert_eq!(soft, ["L3_scores", "cursor", "L3_kv8"]);
            assert_eq!(node_inputs(&gb16, "L3_attn_prep").len(), 8);
            // a different recipe: the fingerprint covers the dtypes
            assert_ne!(gb16.fingerprint("d"), gb8.fingerprint("d"));
            // the FP8 tables are layer weights, bound like the norms
            assert!(is_weight_or_table("L3_kv8"));
        }
    }

    /// The rows of a prefill tile, pinned here (the law only bounds an FP8 tile by a BF16 one).
    #[test]
    fn a_tile_has_the_same_rows_for_either_cache() {
        const MAX: u64 = 512;
        for asked in [512, 256, 128] {
            assert_eq!(kv_tile_rows(asked, KvDtype::KvFp8, MAX), asked);
            assert_eq!(kv_tile_rows(asked, KvDtype::KvBf16, MAX), asked);
        }
    }

    /// Every channel of a head lands on one row of the same 128-row block, for both dtypes (a
    /// bijection: checked over the whole 256-channel domain), and the FP8 order is the BF16 order
    /// followed by the softmax's P byte order.
    #[test]
    fn v_rows_are_a_permutation_inside_each_block() {
        use crate::decisions::{kv8_vpos, kv_wv_row, lane256};
        for d in [KvDtype::KvBf16, KvDtype::KvFp8] {
            let mut seen = [false; 256];
            for c in 0..256u64 {
                let r = kv_wv_row(c, 256, d);
                assert!(r < 256 && r / 128 == c / 128, "{d:?}: channel {c} -> row {r}");
                assert!(!seen[r as usize], "{d:?}: row {r} taken twice");
                seen[r as usize] = true;
            }
            let mut seen = [false; 128];
            for c in 0..128u64 {
                let r = kv_wv_row(c, 128, d) as usize;
                assert!(r < 128 && !seen[r]);
                seen[r] = true;
            }
        }
        for c in 0..256u64 {
            assert_eq!(kv_wv_row(c, 256, KvDtype::KvFp8), kv8_vpos(lane256(c)));
            assert_eq!(kv_wv_row(c, 256, KvDtype::KvBf16), lane256(c));
        }
    }

    #[test]
    fn only_trunk_prefixes_follow_the_setting() {
        for p in ["L0_", "L63_", "L_"] {
            assert!(is_trunk_prefix(p), "{p}");
        }
        for p in ["M_", "D0_", "L3", "Lx_", "G_", ""] {
            assert!(!is_trunk_prefix(p), "{p}");
        }
        // today the trunk takes the configured dtype (a policy, pinned here, not a sealed law)
        let f = spec_27b(KvDtype::KvFp8);
        assert_eq!(trunk_dtype(&f), KvDtype::KvFp8);
        assert_eq!(cache_dtype(&f, "L3_"), KvDtype::KvFp8);
        assert_eq!(cache_dtype(&f, "M_"), KvDtype::KvBf16);
        assert_eq!(trunk_dtype(&spec_27b(KvDtype::KvBf16)), KvDtype::KvBf16);
        // the V permutation blocks of the kernels (attn_prep VPERM / VPERM8)
        assert_eq!(crate::decisions::kv_vperm_rows(KvDtype::KvBf16), 128);
        assert_eq!(crate::decisions::kv_vperm_rows(KvDtype::KvFp8), 256);
    }

    /// The read-back's batch offsets follow the cache layout the attention prep writes
    /// (`attn_prep_gaudi2.c`): a `{head_dim, C, nkv * nch}` tensor whose batch `ch * nkv + g`
    /// holds kv head g of chunk ch. The verified `kv_batches_apart` only rules out overlap;
    /// this pins today's order.
    #[test]
    fn batch_offsets_follow_the_chunk_major_cache_layout() {
        for (dh, nkv, nch) in [(256u64, 4u64, 3u64), (128, 2, 5), (256, 1, 2)] {
            let row = crate::core::kv_cache::row_bytes(1, dh, KvDtype::KvBf16);
            let elem = row / dh;
            let head = KV_CHUNK * row;
            // byte of element (channel c, position p, batch b) of the {dh, C, nkv * nch} tensor
            let at = |c: u64, p: u64, b: u64| ((b * KV_CHUNK + p) * dh + c) * elem;
            for ch in 0..nch {
                for g in 0..nkv {
                    let b = ch * nkv + g;
                    let off = kv_batch_off(ch, g, nkv, head);
                    assert_eq!(off, at(0, 0, b), "dh {dh} nkv {nkv}: chunk {ch} head {g}");
                    // the batch's last element lies inside it, and the next batch starts at its end
                    assert_eq!(off + head - elem, at(dh - 1, KV_CHUNK - 1, b));
                    assert_eq!(off + head, at(0, 0, b + 1));
                }
            }
        }
    }

    #[test]
    fn k8v4_graphs_carry_asymmetric_v_and_v4dq_and_combine_k8v4() {
        let (b, f, k4) = (
            spec_27b(KvDtype::KvBf16),
            spec_27b(KvDtype::KvFp8),
            spec_27b(KvDtype::KvK8v4),
        );
        // Both single-group (8192 = 2 chunks) and multi-group (32768 = 8 chunks) decode & verify
        for (ctx, nch) in [(8192u64, 2u64), (32768u64, 8u64)] {
            for (gb16, gb8, gbk4) in [
                (
                    build_decode_step_graph(&b, ctx, nch, &[]),
                    build_decode_step_graph(&f, ctx, nch, &[]),
                    build_decode_step_graph(&k4, ctx, nch, &[]),
                ),
                (
                    spec::build_spec_step_graph(&b, ctx, nch, 8, 8, None, &[]),
                    spec::build_spec_step_graph(&f, ctx, nch, 8, 8, None, &[]),
                    spec::build_spec_step_graph(&k4, ctx, nch, 8, 8, None, &[]),
                ),
            ] {
                let batch = 4 * nch;
                let (kdt, kdims, kbytes) = tensor(&gbk4, "L3_kcache").unwrap();
                assert_eq!((kdt, kdims), (SynDataType::Fp8_143, vec![256, KV_CHUNK, batch]));
                let (vdt, vdims, vbytes) = tensor(&gbk4, "L3_vcache").unwrap();
                assert_eq!((vdt, vdims), (SynDataType::Uint8, vec![128, KV_CHUNK, batch]));
                let (sdt, sdims, sbytes) = tensor(&gbk4, "L3_vscale").unwrap();
                assert_eq!((sdt, sdims), (SynDataType::Bf16, vec![4, KV_CHUNK, batch]));
                assert_eq!(kbytes * 2, tensor(&gb16, "L3_kcache").unwrap().2);
                assert_eq!(vbytes * 4, tensor(&gb16, "L3_vcache").unwrap().2);
                // 392 B/pos/head vs 512 fp8 / 1024 bf16
                let total_k4 = kbytes + vbytes + sbytes;
                let total_f8 = tensor(&gb8, "L3_kcache").unwrap().2
                    + tensor(&gb8, "L3_vcache").unwrap().2;
                assert_eq!(total_k4 * 512, total_f8 * 392);
                assert!(tensor(&gbk4, "L3_kv8").is_some());
                let views = gbk4.node_io_views();
                assert!(views.iter().any(|n| n.guid == "gaudium_attn_v4dq"));
                assert!(views.iter().any(|n| n.guid == "gaudium_attn_combine_k8v4"));
                assert!(views
                    .iter()
                    .filter(|n| n.guid == "gaudium_attn_prep" && n.name == "L3_attn_prep")
                    .all(|n| n.outputs.len() == 4 && n.inputs.len() == 9));
                // P stays BF16 so PV GEMM runs in BF16 after v4dq
                for n in views.iter().filter(|n| n.guid == "gaudium_attn_softmax_chunk") {
                    assert!(n.inputs.last().is_some_and(|t| t.name.ends_with("_kv8")));
                }
                assert_ne!(gbk4.fingerprint("d"), gb8.fingerprint("d"));
            }
        }
        // k8v4 shares BF16 W_v lane256 order and 128-row VPERM block
        assert_eq!(crate::decisions::kv_vperm_rows(KvDtype::KvK8v4), 128);
        for c in 0..256u64 {
            assert_eq!(
                crate::decisions::kv_wv_row(c, 256, KvDtype::KvK8v4),
                crate::decisions::kv_wv_row(c, 256, KvDtype::KvBf16)
            );
        }
    }

    /// Positions that lengthen q and k take room from the scales: norm weights that still fit without
    /// the gain are refused with it, never saturated.
    #[test]
    fn longer_rotated_pairs_take_room_from_the_scales() {
        use crate::core::kv_cache::{ROWS_GAIN, SCORE_UNIT};
        let s = spec_27b(KvDtype::KvFp8);
        let table = |w: f32, gain: f32| {
            let norm: Vec<u8> = w.to_le_bytes().repeat(256);
            table_bytes_rows(&s, 3, &norm, &norm, gain)
        };
        let plain = table(1.0, 1.0).unwrap();
        assert_eq!(plain.len(), (KV8_TABLE_LEN * 4) as usize);
        // the gain lengthens queries and keys alike, so their multipliers stay as they are
        assert_eq!(table(1.0, 1.1386).unwrap(), plain);
        // norm weights just inside the largest code: with the gain a query or a key saturates
        let k = f32::from_le_bytes([plain[16], plain[17], plain[18], plain[19]]);
        let root = (s.head_dim as f32).sqrt();
        let near = 0.95 * crate::fp8::FP8_MAX * (1.0 / (k * root)).min(k * ROWS_GAIN / SCORE_UNIT);
        assert_eq!(table(near, 1.0).unwrap(), plain);
        assert!(table(near, 1.1386).unwrap_err().contains("layer 3"));
    }

    #[test]
    fn k8v4_per_lane_kv_bytes() {
        use crate::core::kv_cache::{k_row_bytes, v_scale_row_bytes};
        use crate::decisions::kv_v_code_row_bytes;

        const GIB: u64 = 1 << 30;
        let n_attn = 16u64;
        let n_kv = 4u64;
        let dh = 256u64;
        let lane_bytes = |ctx: u64, d: KvDtype| -> u64 {
            let k = n_attn * ctx * k_row_bytes(n_kv, dh, d);
            let vc = n_attn * ctx * kv_v_code_row_bytes(n_kv, dh, d);
            let vs = n_attn * ctx * v_scale_row_bytes(n_kv, dh, d);
            k + vc + vs
        };

        // 128K context per lane: 8.00 GiB (bf16), 4.00 GiB (fp8), 3.0625 GiB (k8v4)
        let b128 = lane_bytes(131_072, KvDtype::KvBf16);
        let f128 = lane_bytes(131_072, KvDtype::KvFp8);
        let k128 = lane_bytes(131_072, KvDtype::KvK8v4);
        assert_eq!(b128, 8 * GIB);
        assert_eq!(f128, 4 * GIB);
        assert_eq!(k128 * 512, f128 * 392);

        // 256K context per lane: 16.00 GiB (bf16), 8.00 GiB (fp8), 6.125 GiB (k8v4)
        let b256 = lane_bytes(262_144, KvDtype::KvBf16);
        let f256 = lane_bytes(262_144, KvDtype::KvFp8);
        let k256 = lane_bytes(262_144, KvDtype::KvK8v4);
        assert_eq!(b256, 16 * GIB);
        assert_eq!(f256, 8 * GIB);
        assert_eq!(k256, 2 * k128);
    }

    #[test]
    fn dflash2_chain_verify_uses_k8v4_trunk_and_bf16_drafter_caches() {
        let dc = spec::dflash2::DFlash2Cfg::from_json(spec::dflash2::tests::CFG_27B).unwrap();
        let k4 = spec_27b(KvDtype::KvK8v4);
        let gb =
            spec::dflash2_step::build_step_graph_as(&k4, &dc, 8192, 2, dc.block, dc.block, &[], false);
        assert_eq!(tensor(&gb, "L3_kcache").unwrap().0, SynDataType::Fp8_143);
        assert_eq!(tensor(&gb, "L3_vcache").unwrap().0, SynDataType::Uint8);
        assert_eq!(tensor(&gb, "L3_vscale").unwrap().0, SynDataType::Bf16);
        assert!(tensor(&gb, "L3_kv8").is_some());
        // Drafter context caches stay BF16 (non-trunk D<l>_ prefix).
        assert_eq!(tensor(&gb, "D0_kcache").unwrap().0, SynDataType::Bf16);
        assert_eq!(tensor(&gb, "D0_vcache").unwrap().0, SynDataType::Bf16);
        assert!(tensor(&gb, "D0_vscale").is_none());
        let views = gb.node_io_views();
        assert!(views.iter().any(|n| n.guid == "gaudium_attn_v4dq"));
        assert!(views.iter().any(|n| n.guid == "gaudium_attn_combine_k8v4"));
    }
}

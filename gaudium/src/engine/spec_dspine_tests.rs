//! Tests of the DSpine drafter sections (`engine::shared::drafts::dspine`) on this family's verify step.

use crate::engine::shared::drafts::draft_vocab;
use std::borrow::Cow;
use std::path::Path;
use crate::engine::shared::drafts::dspine::tests::*;
use crate::engine::shared::drafts::dspine::*;
use crate::synapse::ffi::SynDataType;
use crate::synapse::graph::GraphBuilder;
use crate::fp8::f32_to_bf16_rne;
use crate::json::{parse_json, JsonValue};
use crate::synapse::recipe_cache::Sha256;
use crate::synapse::upload::ChunkHeads;
use crate::verified::LookupMode;

/// The configuration of the 27B model's DSpine drafter.
pub(crate) const DSPINE_27B: &str = r#"{
  "architectures": ["DFlashDraftModel"], "block_size": 16,
  "code_bridge_second_pass": {"first_exact": 4, "head_topk": 16, "mode": "serial_table"},
  "dflash_config": {
    "draft_block_causal": true, "mask_token_id": 248070,
    "selected_prefix_code_bridge": {"code_size": 1024, "eps": 1e-06, "kappa": 10.0, "rank": 512},
    "selected_prefix_decode_mode": "serial",
    "selected_prefix_feature_layers": [1, 2, 3, 4, 5],
    "selected_prefix_feature_write_mode": "independent",
    "selected_prefix_feature_writes": true,
    "selected_prefix_last_write_refine": {"head_topk": 16, "kind": "exact_sender", "version": 1, "weight": 1.0},
    "selected_prefix_terminal": false,
    "target_layer_ids": [1, 16, 31, 46, 61]
  },
  "head_dim": 128, "hidden_size": 5120, "intermediate_size": 17408,
  "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
  "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
  "sliding_window": 8192, "vocab_size": 248320
}"#;

#[test]
fn the_count_of_layers_is_bounded() {
    // the file lists its writing layers and names the last one, so both follow the count
    let read = |t: &str| {
        let n = parse_json(t).unwrap().get("num_hidden_layers").and_then(JsonValue::as_u64).unwrap();
        let few = n.min(crate::model_spec::MAX_LAYERS);
        let writers: Vec<String> = (1..=few).map(|l| l.to_string()).collect();
        let t = t.replace("[1, 2, 3, 4, 5]", &format!("[{}]", writers.join(",")));
        let t = t.replace(r#""first_exact": 4"#, &format!(r#""first_exact": {}"#, few - 1));
        DSpineCfg::from_json(&t).map(|c| c.nl as u64)
    };
    crate::model_spec::assert_layers_bounded(CFG_27B, r#""num_hidden_layers": 5"#, read);
}

#[test]
fn every_graph_that_writes_a_cache_keeps_it_from_the_compiler() {
    let spec = target_27b();
    let dc = DSpineCfg::from_json(CFG_27B).unwrap();
    // the verify step of #180 (16 rows, two chunks) with and without the drafter
    for d in [None, Some(&dc)] {
        for (t, nch) in [(16, 2), (16, 1), (8, 64)] {
            let gb = super::build_spec_step_graph(&spec, 4096 * nch, nch, t, 16, d, &[]);
            // 16 attention layers write K and V (and the drafter its context caches)
            assert!(assert_partial_caches_kept(&gb) >= 32);
        }
    }
    let ctx = build_ctx_graph(&spec, &dc, 512, 8192, &[]);
    assert!(assert_partial_caches_kept(&ctx) > 0);
    for coupled in [false, true] {
        let blk = build_block0_graph(&spec, &dc, 8192, &[], coupled);
        assert!(assert_partial_caches_kept(&blk) > 0);
    }
    // the decode step and the plain prefill tile
    let step = crate::engine::qwen3::build_decode_step_graph(&spec, 8192, 2, &[]);
    assert_eq!(assert_partial_caches_kept(&step), 32);
    let tile = crate::engine::qwen3::build_prefill_attn_layer_graph(&spec, 256, 8192, 2, &[]);
    assert_eq!(assert_partial_caches_kept(&tile), 2);
    // a graph without caches keeps the reuse (and the key it had)
    let embed = crate::engine::qwen3::build_embed_graph(&spec, 16);
    assert_eq!(assert_partial_caches_kept(&embed), 0);
    assert!(!embed.persistent_reuse_off());
}

#[test]
fn config_contract_is_read_and_checked() {
    let c = DSpineCfg::from_json(CFG_27B).unwrap();
    assert_eq!(c.block, 16);
    assert_eq!(c.nl, 5);
    assert_eq!((c.code_size, c.rank), (1024, 512));
    assert_eq!(c.mask_id, 248070);
    assert_eq!(c.window, 8192);
    assert_eq!(c.taps, vec![1, 16, 31, 46, 61]);
    c.check_target(&target_27b()).unwrap();

    // a checkpoint without a sliding window attends to the whole context
    let full = CFG_27B.replace("\"sliding_window\": 8192", "\"sliding_window\": null");
    assert!(DSpineCfg::from_json(&full).unwrap().window > 1 << 20);
    // anything the device graph does not implement fails loudly
    for (from, to) in [
        ("\"head_topk\": 16, \"kind\"", "\"head_topk\": 8, \"kind\""),
        (
            "\"selected_prefix_terminal\": false",
            "\"selected_prefix_terminal\": true",
        ),
        (
            "\"draft_block_causal\": true",
            "\"draft_block_causal\": false",
        ),
        ("\"rank\": 512", "\"rank\": 640"),
        ("[1, 2, 3, 4, 5]", "[1, 2, 3]"),
    ] {
        assert!(
            DSpineCfg::from_json(&CFG_27B.replace(from, to)).is_err(),
            "{from}"
        );
    }
    // a drafter for another target is refused
    let other = CFG_27B.replace("\"hidden_size\": 5120", "\"hidden_size\": 4096");
    assert!(DSpineCfg::from_json(&other)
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
        "ds_TG",
        "ds_R3",
        "ds_wnext4",
        "D2_W_gate",
        "D0_qn_w",
        "rope128_s",
    ] {
        assert!(is_drafter_weight(w), "{w}");
    }
    for a in [
        "D0_q",
        "D0_sc",
        "blk_drafts",
        "ctx_cat",
        "L0_W_o",
        "D0_kcache",
    ] {
        assert!(!is_drafter_weight(a), "{a}");
    }
}

#[test]
fn context_rings_are_chosen_by_window_kernels_and_size() {
    let mut dc = DSpineCfg::from_json(CFG_27B).unwrap();
    assert_eq!(dc.window, 8192);
    // serving context: the window is far shorter, a ring holds window + tile + guard
    dc.plan_context(262_144, 512, true);
    assert_eq!(dc.ring, 8960);
    assert_eq!(dc.ring % 128, 0);
    assert_eq!(dc.ctx_rows(262_144), 8960);
    // no ring kernels in the kernel directory: linear caches
    dc.plan_context(262_144, 512, false);
    assert_eq!((dc.ring, dc.ctx_rows(262_144)), (0, 262_144));
    // a context no longer than the window, or one a ring would not be smaller than
    dc.plan_context(4096, 512, true);
    assert_eq!((dc.ring, dc.ctx_rows(4096)), (0, 4096));
    dc.plan_context(8192, 512, true);
    assert_eq!(dc.ring, 0);
    dc.plan_context(8960, 512, true);
    assert_eq!(dc.ring, 0);
    dc.plan_context(12_288, 512, true);
    assert_eq!(dc.ring, 8960);
}

/// The slot arithmetic of the ring kernels (`gaudium_ds_ctxr`, `gaudium_ds_softr`), written
/// with the window slot arithmetic, against the positions a block row may read.
#[test]
fn ring_slots_of_a_window_are_its_positions() {
    let ds_win_rows = |window: u64, t: u64, span: u64| window.saturating_sub(1).saturating_sub(t).min(span);
    let ds_win_low = |nv: u64, hi: u64| nv.min(hi);
    let ds_win_wrap = |nv: u64, hi: u64| nv.saturating_sub(hi);
    use std::collections::BTreeSet;
    for (rg, w, tmax) in [(384u64, 100u64, 16u64), (512, 200, 16), (1024, 513, 64), (768, 64, 128)] {
        assert!(rg % 128 == 0 && rg >= w + tmax + 128, "the glue's condition on a ring");
        for cur in (0..3 * rg + 7).step_by(37).chain([rg - 1, rg, rg + 1, 2 * rg]) {
            for flo in [0u64, cur / 2, cur] {
                let span = cur.saturating_sub(flo);
                // the slot after the newest context row, in 1..=rg
                let hi = (cur + rg - 1) % rg + 1;
                // slots the pass of this step writes
                let written: BTreeSet<u64> = (0..tmax).map(|t| (cur + t) % rg).collect();
                for t in 0..tmax.min(16) {
                    let nv = ds_win_rows(w, t, span);
                    let (low, wrap) = (ds_win_low(nv, hi), ds_win_wrap(nv, hi));
                    let slots: BTreeSet<u64> = (hi - low..hi).chain(rg - wrap..rg).collect();
                    let want: BTreeSet<u64> = (cur - nv..cur).map(|p| p % rg).collect();
                    assert_eq!(slots, want, "rg {rg} w {w} cur {cur} flo {flo} t {t}");
                    assert_eq!(slots.len() as u64, nv, "no slot is read twice");
                    assert!(slots.is_disjoint(&written), "a pass never writes a visible slot");
                    // the oldest visible position: the window's start or the request's
                    assert_eq!(cur - nv, (cur + t).saturating_sub(w - 1).max(flo).min(cur));
                }
            }
        }
    }
}

/// `ChunkHeads` of `bytes` as an upload that stages `piece` bytes at a time takes them.
fn heads_as_uploaded(bytes: &[u8], piece: usize) -> ChunkHeads {
    let mut t = ChunkHeads::new(bytes, LM_HEADS_STEP, LM_HEADS_WIDTH);
    for (i, c) in bytes.chunks(piece).enumerate() {
        t.feed(bytes[i * piece..].as_ptr(), c);
    }
    assert!(t.complete());
    t
}

#[test]
fn readout_samples_distinguish_another_matrix_from_a_changed_mapping() {
    let mut weights = vec![42u8; LM_HEADS_STEP * 35 + 2];
    let heads = heads_as_uploaded(&weights, 4000);
    let original = Cow::Borrowed(weights.as_slice());
    assert!(checked_readout_heads(&heads, &original).unwrap().is_some());
    let other = weights.clone();
    assert!(checked_readout_heads(&heads, &Cow::Borrowed(&other)).unwrap().is_none());
    assert!(checked_readout_heads(&heads, &Cow::Owned(other)).unwrap().is_none());
    // No allocation change, just the first byte of the last partial chunk.
    weights[35 * LM_HEADS_STEP] ^= 1;
    assert!(checked_readout_heads(&heads, &Cow::Borrowed(&weights)).is_err());
}

#[test]
fn cache_keys_from_upload_samples_are_the_keys_read_from_the_matrix() {
    // the keys as they were computed before the samples existed, line for line
    fn tables_key_read(dims: [u64; 4], lm: &[u8], cb: &[u8], floats: [&[f32]; 3]) -> String {
        let mut h = Sha256::new();
        h.update_str("gaudium-dspine-serial-tables-v1");
        for d in dims {
            h.update_u64(d);
        }
        for bytes in [lm, cb] {
            h.update_u64(bytes.len() as u64);
            for chunk in bytes.chunks(1 << 16) {
                h.update(&chunk[..chunk.len().min(64)]);
            }
        }
        for f in floats {
            for x in f.iter().step_by(17) {
                h.update(&x.to_le_bytes());
            }
        }
        h.finalize_hex()
    }
    fn fp8_key_read(name: &str, src: &[u8], n: usize, k: usize) -> String {
        let mut h = Sha256::new();
        h.update_str("gaudium-dspine-fp8-v1");
        h.update_u64(n as u64);
        h.update_u64(k as u64);
        for chunk in src.chunks(1 << 14) {
            h.update(&chunk[..chunk.len().min(32)]);
        }
        format!("{name}-{}", &h.finalize_hex()[..16])
    }
    let bytes = |n: usize, seed: usize| -> Vec<u8> {
        (0..n)
            .map(|i| ((i + seed).wrapping_mul(2654435761) >> 9) as u8)
            .collect()
    };
    let dims = [48u64, 1000, 96, 8];
    let cb = bytes(96_000, 5);
    let fl: Vec<f32> = (0..300).map(|i| i as f32 * 0.37 - 5.0).collect();
    let floats = [&fl[..48], &fl[48..200], &fl[200..]];
    // lengths that end on and off both grids, and one shorter than a sample
    for n in [
        0usize,
        17,
        1 << 14,
        (1 << 16) + 40,
        3 * (1 << 16),
        5 * (1 << 16) + (1 << 14) + 31,
        1000 * 48 * 2,
    ] {
        let lm = bytes(n, 1);
        let (rows, k) = (n / 96, 48);
        let t_read = tables_key_read(dims, &lm, &cb, floats);
        let f_read = fp8_key_read("ds_W_lmd", &lm, rows, k);
        assert_eq!(serial_tables_key(dims, &lm, None, &cb, floats), t_read);
        assert_eq!(fp8_cache_key("ds_W_lmd", &lm, rows, k, None), f_read);
        for piece in [1usize << 12, 100_003, 1 << 20] {
            let heads = heads_as_uploaded(&lm, piece);
            // (both keys take the samples: neither reads the matrix)
            for (step, width) in [TABLES_KEY_GRID, FP8_KEY_GRID] {
                assert!(heads.heads_of(&lm, step, width).is_some(), "n {n} grid {step}/{width}");
            }
            assert_eq!(serial_tables_key(dims, &lm, Some(&heads), &cb, floats), t_read, "n {n}");
            assert_eq!(fp8_cache_key("ds_W_lmd", &lm, rows, k, Some(&heads)), f_read, "n {n}");
            // samples of another slice are not used: a different matrix, its own key
            let other = bytes(n, 2);
            assert_eq!(
                serial_tables_key(dims, &other, Some(&heads), &cb, floats),
                tables_key_read(dims, &other, &cb, floats)
            );
            assert_eq!(
                fp8_cache_key("ds_W_lmd", &other, rows, k, Some(&heads)),
                fp8_key_read("ds_W_lmd", &other, rows, k)
            );
        }
    }
    // (and the keys do tell two matrices apart)
    let (a, b) = (bytes(1 << 17, 1), bytes(1 << 17, 2));
    assert_ne!(fp8_key_read("x", &a, 1, 1), fp8_key_read("x", &b, 1, 1));
}

#[test]
fn cached_fp8_codes_are_mapped_and_equal_the_codes_built_and_read() {
    let dir = std::env::temp_dir().join(format!("gaudium-dsf8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (n, k) = (64usize, 96usize);
    let src: Vec<u8> = (0..n * k)
        .flat_map(|i| f32_to_bf16_rne(((i * 37 % 199) as f32 - 99.0) / 64.0).to_le_bytes())
        .collect();
    // no cache directory: built at every load
    let (plain, plain_sc, hit) = fp8_through_cache(None, "D0_W_up", &src, n, k, None).unwrap();
    assert!(!hit && matches!(plain, Fp8Codes::Built(_)) && plain.as_bytes().len() == n * k);
    // first load: built and stored; later loads: the stored file, mapped
    let (built, built_sc, hit) = fp8_through_cache(Some(&dir), "D0_W_up", &src, n, k, None).unwrap();
    assert!(!hit && matches!(built, Fp8Codes::Built(_)));
    assert_eq!((built.as_bytes(), &built_sc), (plain.as_bytes(), &plain_sc));
    let heads = heads_as_uploaded(&src, 1000);
    for h in [None, Some(&heads)] {
        let (codes, sc, hit) = fp8_through_cache(Some(&dir), "D0_W_up", &src, n, k, h).unwrap();
        assert!(hit && matches!(codes, Fp8Codes::Mapped(_)));
        assert_eq!((codes.as_bytes(), &sc), (plain.as_bytes(), &plain_sc));
    }
    // the mapped codes are the file the plain reader returns, under the key read from `src`
    let key = fp8_cache_key("D0_W_up", &src, n, k, None);
    let (read, read_sc) = crate::fp8::cache_load_fp8(&dir, &key, n, k).unwrap().unwrap();
    assert_eq!((&read[..], &read_sc), (plain.as_bytes(), &plain_sc));
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    // another matrix under the same name has its own entry
    let mut other = src.clone();
    other[1] ^= 0x80;
    let (_, _, hit) = fp8_through_cache(Some(&dir), "D0_W_up", &other, n, k, None).unwrap();
    assert!(!hit);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 4);
    // a file too small to map is still read
    let tiny: Vec<u8> = [1.0f32, -2.0, 0.5].iter().flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes()).collect();
    let (t0, t0_sc, hit) = fp8_through_cache(Some(&dir), "tiny", &tiny, 1, 3, None).unwrap();
    assert!(!hit);
    let (t1, t1_sc, hit) = fp8_through_cache(Some(&dir), "tiny", &tiny, 1, 3, None).unwrap();
    assert!(hit && matches!(t1, Fp8Codes::Built(_)));
    assert_eq!((t1.as_bytes(), &t1_sc), (t0.as_bytes(), &t0_sc));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cached_serial_tables_are_mapped_and_split_where_the_built_ones_are() {
    let dir = std::env::temp_dir().join(format!("gaudium-dstab-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (tg, tsv): (Vec<u8>, Vec<u8>) = ((0..40u8).collect(), (100..180u8).collect());
    let built = SerialTables::built(tg.clone(), tsv.clone());
    assert_eq!((built.tg(), built.tsv()), (&tg[..], &tsv[..]));
    // the file as a load stores it
    let path = dir.join("dspine-tables-test.bin");
    std::fs::write(&path, [&tg[..], &tsv[..]].concat()).unwrap();
    let cached = SerialTables::cached(&path, tg.len(), tsv.len()).expect("cached");
    assert!(cached.map.is_some());
    assert_eq!((cached.tg(), cached.tsv()), (&tg[..], &tsv[..]));
    // a file of another size (other dimensions, a short write) is not the tables
    assert!(SerialTables::cached(&path, tg.len(), tsv.len() + 1).is_none());
    assert!(SerialTables::cached(&path, tg.len() - 1, tsv.len()).is_none());
    // a file too small to map is read
    std::fs::write(&path, [1u8, 2, 3]).unwrap();
    let small = SerialTables::cached(&path, 1, 2).expect("read");
    assert!(small.map.is_none());
    assert_eq!((small.tg(), small.tsv()), (&[1u8][..], &[2u8, 3][..]));
    assert!(SerialTables::cached(&path, 2, 2).is_none());
    assert!(SerialTables::cached(&dir.join("absent.bin"), tg.len(), tsv.len()).is_none());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_full_vocabulary_readout_reads_the_matrix_itself_and_a_subset_a_copy() {
    let mut spec = target_27b();
    spec.vocab = 1024;
    let row = 6usize;
    let full: Vec<u8> = (0..spec.vocab as usize * row).map(|i| (i * 7 % 251) as u8).collect();
    let gathered = |ids: &[i32]| -> Vec<u8> {
        let mut dst = Vec::with_capacity(ids.len() * row);
        for &id in ids {
            let o = id as usize * row;
            dst.extend_from_slice(&full[o..o + row]);
        }
        dst
    };
    for (bad, size) in [(-1, row), (1024, row), (0, 0), (0, row + 1)] {
        assert!(draft_rows_of(Cow::Borrowed(&full[..]), &[bad], size).is_err());
    }
    let rows_of = |ids: &[i32]| draft_rows_of(Cow::Borrowed(&full[..]), ids, row).unwrap();
    // every row in id order (control tokens far below the end, or none): the matrix itself
    for eos in [vec![], vec![7], vec![500, 600], vec![896]] {
        spec.eos_token_ids = eos.clone();
        let ids = draft_vocab::draft_vocab_ids(&spec, spec.vocab);
        assert_eq!(ids, (0..1024).collect::<Vec<i32>>(), "{eos:?}");
        let rows = rows_of(&ids);
        assert!(matches!(rows, Cow::Borrowed(_)));
        assert_eq!((rows.as_ptr(), rows.len()), (full.as_ptr(), full.len()));
    }
    // a control block that would run past the last id repeats the last row: a copy
    spec.eos_token_ids = vec![1000];
    let ids = draft_vocab::draft_vocab_ids(&spec, spec.vocab);
    assert_eq!((ids[895], ids[896], ids[1023]), (895, 1000, 1023));
    assert_eq!(ids.iter().filter(|&&i| i == 1023).count(), 105);
    let rows = rows_of(&ids);
    assert!(matches!(rows, Cow::Owned(_)));
    assert_eq!(rows, gathered(&ids));
    // a subset (lowest ids, then the control block), a prefix, one row out of place
    spec.eos_token_ids = vec![900];
    let sub = draft_vocab::draft_vocab_ids(&spec, 512);
    assert_eq!((sub.len(), sub[383], sub[384]), (512, 383, 900));
    let prefix: Vec<i32> = (0..512).collect();
    let mut swapped: Vec<i32> = (0..1024).collect();
    swapped.swap(1022, 1023);
    for ids in [&sub, &prefix, &swapped] {
        let rows = rows_of(ids);
        assert!(matches!(rows, Cow::Owned(_)));
        assert_eq!(rows, gathered(ids));
    }
    // an owned matrix (produced on read) is handed on, not copied
    let rows = draft_rows_of(Cow::Owned(full.clone()), &(0..1024).collect::<Vec<i32>>(), row)
        .unwrap();
    assert!(matches!(rows, Cow::Owned(_)));
    assert_eq!(rows, full);
}

#[test]
fn draft_readout_rows_follow_the_request_and_the_fp8_copy() {
    use crate::verified::{ds_draft_mapped, ds_draft_rows};
    let v = 248_320u64;
    // no subset asked: every row with an FP8 copy of the readout, the plain readout without
    assert_eq!(ds_draft_rows(0, v, true), v);
    assert_eq!(ds_draft_rows(0, v, false), 0);
    // a subset asked is kept either way
    assert_eq!(ds_draft_rows(98_304, v, true), 98_304);
    assert_eq!(ds_draft_rows(98_304, v, false), 98_304);
    // only a proper subset maps rows to token ids
    assert!(ds_draft_mapped(98_304, v));
    assert!(!ds_draft_mapped(v, v) && !ds_draft_mapped(0, v));
}

#[test]
fn draft_vocabulary_and_fp8_layers_change_only_the_drafter() {
    let spec = target_27b();
    let base = DSpineCfg::from_json(CFG_27B).unwrap();
    assert_eq!((base.nvd, base.fp8), (0, false));
    let mut dc = base.clone();
    dc.nvd = 98_304;
    dc.fp8 = true;
    let g0 = super::build_spec_step_graph(&spec, 4096, 1, 8, 16, Some(&base), &[]);
    let g1 = super::build_spec_step_graph(&spec, 4096, 1, 8, 16, Some(&dc), &[]);
    let s0 = g0.persistent_tensor_specs();
    let s1 = g1.persistent_tensor_specs();
    let d1 = |n: &str| s1.iter().find(|t| t.0 == n).map(|t| (t.1, t.2.clone()));
    // the block readout streams the draft rows; candidates map back to token ids
    assert_eq!(
        d1("ds_W_lmd"),
        Some((SynDataType::Bf16, vec![5120, 98_304]))
    );
    assert_eq!(
        d1("blk_logits"),
        Some((SynDataType::Bf16, vec![98_304, 16]))
    );
    assert_eq!(d1("ds_dv_ids"), Some((SynDataType::Int32, vec![1, 98_304])));
    assert_eq!(d1("blk_cand_l"), Some((SynDataType::Int32, vec![16, 16])));
    assert_eq!(d1("blk_cand"), Some((SynDataType::Int32, vec![16, 16])));
    // the verify readout keeps the full head
    assert_eq!(d1("logits"), Some((SynDataType::Bf16, vec![248_320, 8])));
    // FP8 layers: codes + per-channel scales per matrix, one cast per input site
    assert_eq!(
        d1("D0_W_gate_f8"),
        Some((SynDataType::Fp8_143, vec![5120, 17_408]))
    );
    assert_eq!(
        d1("D0_W_gate_f8s"),
        Some((SynDataType::Float, vec![17_408]))
    );
    let all1 = g1.all_tensor_specs();
    let d1_all = |n: &str| {
        all1.iter()
            .find(|t| t.0 == n)
            .map(|t| (t.1, t.2.clone()))
    };
    assert_eq!(
        d1_all("D2_h2_xq8"),
        Some((SynDataType::Fp8_143, vec![5120, 16]))
    );
    assert_eq!(all1.iter().filter(|t| t.0 == "D2_h2_xq8").count(), 1);
    assert_eq!(d1("D2_h2_xq8"), None);
    assert_eq!(d1("ds_D4_m_cs"), Some((SynDataType::Float, vec![1])));
    // the context pass keeps the BF16 key / value projections; the other BF16 layer
    // matrices are gone from the graph (and from the device plan)
    assert!(d1("D0_W_k").is_some() && d1("D0_W_v").is_some());
    for gone in ["D0_W_q", "D0_W_o", "D0_W_gate", "D0_W_up", "D0_W_down"] {
        assert!(d1(gone).is_none(), "{gone}");
        assert!(s0.iter().any(|t| t.0 == gone), "{gone}");
    }
    // every tensor the options add is planned as a drafter weight or as scratch
    for w in [
        "ds_W_lmd",
        "ds_dv_ids",
        "D0_W_q_f8",
        "D3_W_down_f8s",
        "ds_D1_xin_sa",
    ] {
        assert!(is_drafter_weight(w), "{w}");
    }
    assert!(!is_drafter_weight("D2_h2_xq8") && !is_drafter_weight("blk_cand_l"));
    assert_eq!(fp8_matrix_of("W_q_f8"), Some(("W_q", false)));
    assert_eq!(fp8_matrix_of("W_down_f8s"), Some(("W_down", true)));
    assert_eq!(fp8_matrix_of("kn_w"), None);
    // the trunk of both graphs is the same node list
    let trunk = |g: &GraphBuilder| -> Vec<String> {
        g.node_io_views()
            .iter()
            .filter(|n| n.name.starts_with('L') || n.name == "accept")
            .map(|n| format!("{}:{}", n.guid, n.name))
            .collect()
    };
    assert_eq!(trunk(&g0), trunk(&g1));
    assert_ne!(g0.fingerprint("x"), g1.fingerprint("x"));
    assert_eq!(
        default_fp8_dir(Path::new("/m/Drafter-b16")),
        Path::new("/m/Drafter-b16-gaudium-pc")
    );
}

#[test]
fn gated_step_graph_hands_the_valid_rows_from_the_walk_to_the_next_step() {
    let spec = target_27b();
    let mut dc = DSpineCfg::from_json(CFG_27B).unwrap();
    let plain = super::build_spec_step_graph(&spec, 4096, 1, 16, 16, Some(&dc), &[]);
    let plain_s =
        super::build_spec_step_graph_as(&spec, 4096, 1, 16, 16, Some(&dc), &[], true);
    dc.gate = Some((0.05, 1));
    let gb = super::build_spec_step_graph(&spec, 4096, 1, 16, 16, Some(&dc), &[]);
    let nodes = gb.node_io_views();
    let count = |g: &str| nodes.iter().filter(|n| n.guid == g).count();
    assert_eq!((count("gaudium_ds_gwalk"), count("gaudium_df_walk")), (1, 0));
    assert_eq!((count("gaudium_accept_tn"), count("gaudium_accept_t")), (1, 0));
    let specs = gb.persistent_tensor_specs();
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    // `a_in` / `a_out` = [state slot, valid rows, rows the walk trusts, lookup rows]; the
    // accept's own row is a tensor of its own
    assert_eq!(dims("a_in"), Some(vec![GATE_WORDS]));
    assert_eq!(dims("a_out"), Some(vec![GATE_WORDS]));
    assert_eq!(dims(GATE_ACCEPTED), Some(vec![1]));
    let walk = nodes.iter().find(|n| n.guid == "gaudium_ds_gwalk").unwrap();
    assert_eq!(walk.inputs[2].name, "D4_brms");
    assert_eq!(walk.inputs[3].name, GATE_ACCEPTED);
    // the thresholds are a tensor the drafter uploads, not part of the recipe
    assert_eq!(walk.inputs[4].name, GATE_CFG);
    assert_eq!(dims(GATE_CFG), Some(vec![4]));
    assert!(is_drafter_weight(GATE_CFG));
    assert_eq!(walk.outputs[3].name, "a_out");
    let mut other = dc.clone();
    other.gate = Some((0.3, 2));
    other.gate_cut = 0.9;
    let go = super::build_spec_step_graph(&spec, 4096, 1, 16, 16, Some(&other), &[]);
    assert_eq!(go.fingerprint("x"), gb.fingerprint("x"));
    let accept = nodes.iter().find(|n| n.guid == "gaudium_accept_tn").unwrap();
    assert_eq!(accept.inputs[5].name, "a_in");
    assert_eq!(accept.outputs[0].name, GATE_ACCEPTED);
    // every recurrent row kernel of the trunk reads the two-entry slot
    for n in nodes.iter().filter(|n| n.guid == "gaudium_gdn_f32" || n.guid == "gaudium_gdn_prep") {
        assert!(n.inputs.iter().any(|t| t.name == "a_in"), "{}", n.guid);
    }
    // the drafter's block and next ids still follow the accept's row
    let ids = nodes.iter().find(|n| n.guid == "gaudium_df_ids").unwrap();
    assert_eq!(ids.inputs[1].name, GATE_ACCEPTED);
    assert_ne!(gb.fingerprint("x"), plain.fingerprint("x"));
    // the sampled family keeps the plain accept and the coupled walk
    let gs =
        super::build_spec_step_graph_as(&spec, 4096, 1, 16, 16, Some(&dc), &[], true);
    assert_eq!(gs.fingerprint("x"), plain_s.fingerprint("x"));
}

#[test]
fn a_longer_block_than_the_checkpoints_drafts_more_rows() {
    let spec = target_27b();
    let mut dc = DSpineCfg::from_json(CFG_27B).unwrap();
    assert_eq!(dc.block, 16);
    dc.block = 32;
    let gb = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&dc), &[]);
    let specs = gb.persistent_tensor_specs();
    let all = gb.all_tensor_specs();
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    let all_dims = |n: &str| all.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    assert_eq!(dims("next_ids"), Some(vec![32]));
    assert_eq!(dims("blk_drafts"), Some(vec![31]));
    assert_eq!(dims("blk_scores"), Some(vec![16, 16, 31]));
    assert_eq!(dims("df_ids_blk"), Some(vec![32]));
    assert_eq!(all_dims("D0_qb"), Some(vec![128, 128, 8]));
    assert_eq!(dims("D0_kblk"), Some(vec![128, 128, 8]));
}

#[test]
fn lookup_rows_extend_the_block_ids_and_advance_the_history() {
    let spec = target_27b();
    let mut dc = DSpineCfg::from_json(CFG_27B).unwrap();
    let plain = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&dc), &[]);
    dc.lookup = 16;
    assert_eq!(dc.step_ids(), 32);
    let gb = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&dc), &[]);
    let nodes = gb.node_io_views();
    let specs = gb.persistent_tensor_specs();
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    assert_eq!(dims(LOOKUP_CHAIN), Some(vec![16]));
    assert_eq!(dims("next_ids"), Some(vec![32]));
    assert_eq!(dims(LOOKUP_HIST_IN), Some(vec![4096]));
    assert_eq!(dims(LOOKUP_HIST_OUT), Some(vec![4096]));
    let names = |v: &[crate::synapse::graph::TensorView]| -> Vec<String> {
        v.iter().map(|t| t.name.to_string()).collect()
    };
    let scan = nodes.iter().find(|n| n.guid == "gaudium_pld_scan").unwrap();
    assert_eq!(names(&scan.inputs), [LOOKUP_HIST_IN, "cursor", "a_out", "ids", LOOKUP_CHAIN]);
    let tail = nodes.iter().find(|n| n.guid == "gaudium_pld_tail").unwrap();
    assert_eq!(
        names(&tail.inputs),
        ["pl_part", LOOKUP_HIST_IN, "cursor", "a_out", "ids", LOOKUP_CHAIN]
    );
    assert_eq!(names(&tail.outputs), [LOOKUP_HIST_OUT, "next_ids"]);
    assert_ne!(gb.fingerprint("x"), plain.fingerprint("x"));

    // gated: the walk leaves the chain's valid rows, the tail decides the step's
    dc.gate = Some((0.05, 1));
    let gg = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&dc), &[]);
    let nodes = gg.node_io_views();
    let specs = gg.persistent_tensor_specs();
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    assert_eq!(dims(GATE_WALK), Some(vec![GATE_WORDS]));
    assert_eq!(dims("a_out"), Some(vec![GATE_WORDS]));
    assert_eq!(dims("a_in"), Some(vec![GATE_WORDS]));
    let walk = nodes.iter().find(|n| n.guid == "gaudium_ds_gwalk").unwrap();
    assert_eq!(walk.outputs[3].name, GATE_WALK);
    // (a gated step's lookup rows come from the x kernels, here with the classic cap)
    assert!(dc.lookup_x());
    assert_eq!(dc.lookup_cap(), LOOKUP_MATCH_CLASSIC);
    let scan = nodes.iter().find(|n| n.guid == "gaudium_pld_scanx").unwrap();
    assert_eq!(scan.inputs[2].name, GATE_WALK);
    let tail = nodes.iter().find(|n| n.guid == "gaudium_pld_tailx").unwrap();
    assert_eq!(
        names(&tail.inputs),
        ["pl_part", LOOKUP_HIST_IN, "cursor", GATE_WALK, "ids", LOOKUP_CHAIN, GATE_CFG]
    );
    assert_eq!(names(&tail.outputs), [LOOKUP_HIST_OUT, "next_ids", "a_out"]);
    assert!(!nodes.iter().any(|n| n.guid == "gaudium_pld_tail"));
}

#[test]
fn a_branch_without_a_named_match_searches_as_far_as_its_threshold() {
    assert_eq!(default_lookup_match(None, LookupMode::LookTail), 0);
    assert_eq!(default_lookup_match(Some(6), LookupMode::LookTail), 6);
    for mode in [LookupMode::LookCut, LookupMode::LookRoot] {
        let cap = default_lookup_match(None, mode);
        assert_eq!(cap, LOOKUP_MATCH_MAX);
        assert!(cap >= LOOKUP_BRANCH_MIN, "the default search reaches the default threshold");
        assert_eq!(default_lookup_match(Some(4), mode), 4);
    }
}

#[test]
fn a_longer_match_or_a_branch_takes_the_x_lookup_kernels() {
    let spec = target_27b();
    let mut dc = DSpineCfg::from_json(CFG_27B).unwrap();
    dc.lookup = 16;
    let classic = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&dc), &[]);
    dc.lookup_match = 16;
    assert!(dc.lookup_x());
    let gb = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&dc), &[]);
    let nodes = gb.node_io_views();
    let specs = gb.persistent_tensor_specs();
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    let names = |v: &[crate::synapse::graph::TensorView]| -> Vec<String> {
        v.iter().map(|t| t.name.to_string()).collect()
    };
    assert_eq!(dims("pl_part"), Some(vec![2, 24]));
    assert_eq!(dims("next_ids"), Some(vec![32]));
    let scan = nodes.iter().find(|n| n.guid == "gaudium_pld_scanx").unwrap();
    assert_eq!(names(&scan.inputs), [LOOKUP_HIST_IN, "cursor", "a_out", "ids", LOOKUP_CHAIN]);
    let tail = nodes.iter().find(|n| n.guid == "gaudium_pld_tailx").unwrap();
    assert_eq!(names(&tail.outputs), [LOOKUP_HIST_OUT, "next_ids"]);
    assert!(!nodes.iter().any(|n| n.guid == "gaudium_pld_scan" || n.guid == "gaudium_pld_tail"));
    assert_ne!(gb.fingerprint("x"), classic.fingerprint("x"));
    // another match length is another recipe (the cap is a kernel scalar)
    let mut d8 = dc.clone();
    d8.lookup_match = 8;
    let g8 = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&d8), &[]);
    assert_ne!(g8.fingerprint("x"), gb.fingerprint("x"));

    // gated, with a branch: scan and tail both read the walk's valid rows
    dc.gate = Some((0.25, 1));
    dc.lookup_branch = LookupMode::LookCut;
    let gg = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&dc), &[]);
    let nodes = gg.node_io_views();
    let scan = nodes.iter().find(|n| n.guid == "gaudium_pld_scanx").unwrap();
    assert_eq!(names(&scan.inputs), [LOOKUP_HIST_IN, "cursor", GATE_WALK, "ids", LOOKUP_CHAIN]);
    let tail = nodes.iter().find(|n| n.guid == "gaudium_pld_tailx").unwrap();
    assert_eq!(
        names(&tail.inputs),
        ["pl_part", LOOKUP_HIST_IN, "cursor", GATE_WALK, "ids", LOOKUP_CHAIN, GATE_CFG]
    );
    assert_eq!(names(&tail.outputs), [LOOKUP_HIST_OUT, "next_ids", "a_out"]);
    let mut dr = dc.clone();
    dr.lookup_branch = LookupMode::LookRoot;
    let gr = super::build_spec_step_graph(&spec, 4096, 1, 32, 32, Some(&dr), &[]);
    assert_ne!(gr.fingerprint("x"), gg.fingerprint("x"));
    // the sampled family has no gate: its lookup rows follow the whole block
    let gs = super::build_spec_step_graph_as(&spec, 4096, 1, 32, 32, Some(&dc), &[], true);
    let nodes = gs.node_io_views();
    let tail = nodes.iter().find(|n| n.guid == "gaudium_pld_tailx").unwrap();
    assert_eq!(names(&tail.outputs), [LOOKUP_HIST_OUT, "next_ids"]);
}

/// `lookup_twin` of a gated step with a branch threshold of 4 tokens.
fn twin(seq: &[i32], chain: &[i32], vw: u64, w: usize, mode: LookupMode, ncap: u64) -> LookupTwin {
    lookup_twin(seq, chain, vw, vw, w, mode, ncap, LOOKUP_NMIN_GATED, 4, 0)
}

#[test]
fn the_lookup_twin_appends_what_followed_the_longest_match() {
    // 1 2 3 4 5 6 7 8 | 9 9 | 2 3 4 5 [6]: the block continues the copy
    let seq = [1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 2, 3, 4];
    let chain = [4, 5, 6]; // root 4, drafts 5 6
    let t = twin(&seq, &chain, 3, 7, LookupMode::LookTail, 4);
    assert_eq!((t.n, t.p, t.used), (4, 5, true));
    assert_eq!(t.ids, [4, 5, 6, 7, 8, 9, 9]);
    assert_eq!(t.valid, 7);
    // no earlier occurrence: the block's own layout, the last draft repeated
    let t = twin(&[1, 2, 3, 4], &[4, 50, 60], 3, 6, LookupMode::LookTail, 4);
    assert_eq!((t.n, t.p, t.used), (0, -1, false));
    assert_eq!(t.ids, [4, 50, 60, 60, 60, 60]);
    assert_eq!(t.valid, 3);
    // a one-token match is not enough after a gated walk, and is without the gate
    let t = twin(&[0, 7, 1, 2, 3, 9, 4], &[4, 5, 7], 3, 5, LookupMode::LookTail, 4);
    assert_eq!((t.n, t.used, t.valid), (1, false, 3));
    let t = lookup_twin(&[0, 7, 1, 2, 3, 9, 4], &[4, 5, 7], 3, 3, 5, LookupMode::LookTail, 4, LOOKUP_NMIN, 4, 0);
    assert_eq!((t.n, t.used), (1, true));
    assert_eq!(t.ids, [4, 5, 7, 1, 2]);
}

#[test]
fn a_longer_match_beats_a_more_recent_short_one() {
    // "1 2 3 4 5 6 -> 70 71" far back, "3 4 5 6 -> 80 81" recently: the key ends 1 2 3 4 5 6
    let mut seq = vec![9, 1, 2, 3, 4, 5, 6, 70, 71, 72, 9, 9, 3, 4, 5, 6, 80, 81, 82, 9, 1, 2, 3];
    let chain = [3, 4, 5, 6];
    let short = twin(&seq, &chain, 4, 7, LookupMode::LookTail, 4);
    assert_eq!((short.n, short.p), (4, 15));
    assert_eq!(&short.ids[4..], [80, 81, 82]);
    let long = twin(&seq, &chain, 4, 7, LookupMode::LookTail, 16);
    // (seven tokens: the 9 before "1 2 3 4 5 6" matches too)
    assert_eq!((long.n, long.p), (7, 6));
    assert_eq!(&long.ids[4..], [70, 71, 72]);
    // a repeat continues itself past the end of the sequence
    seq = vec![5, 6, 7, 5, 6, 7, 5];
    let t = twin(&seq, &[5, 6], 2, 8, LookupMode::LookTail, 16);
    assert_eq!(t.ids, [5, 6, 7, 5, 6, 7, 5, 6]);
}

#[test]
fn at_a_cut_chain_the_lookup_rows_start_where_the_mode_says() {
    // the copy source, then the copy so far; the block's drafts go wrong after the first
    let seq = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 99, 10, 11, 12, 13, 14];
    let chain = [14, 15, 77, 78, 79]; // root, one right draft, three wrong ones
    // the walk kept the root and one draft (2 valid rows of 5)
    let tail = twin(&seq, &chain, 2, 9, LookupMode::LookTail, 16);
    assert!(!tail.used);
    assert_eq!(tail.ids, [14, 15, 77, 78, 79, 79, 79, 79, 79]);
    assert_eq!(tail.valid, 2);
    let cut = twin(&seq, &chain, 2, 9, LookupMode::LookCut, 16);
    assert_eq!((cut.n, cut.p, cut.used), (6, 5, true));
    assert_eq!(cut.ids, [14, 15, 16, 17, 18, 19, 20, 99, 10]);
    assert_eq!(cut.valid, 9);
    let root = twin(&seq, &chain, 2, 9, LookupMode::LookRoot, 16);
    assert_eq!((root.n, root.p, root.used), (5, 4, true));
    assert_eq!(root.ids, [14, 15, 16, 17, 18, 19, 20, 99, 10]);
    assert_eq!(root.valid, 9);
    // a whole block: every mode lays the rows after it (the key includes the wrong drafts,
    // which occur nowhere: no rows)
    for mode in [LookupMode::LookTail, LookupMode::LookCut, LookupMode::LookRoot] {
        let t = twin(&seq, &chain, 5, 9, mode, 16);
        assert!(!t.used);
        assert_eq!(t.valid, 5);
    }
    // a short match at a cut chain is not enough (branch minimum 4): the walk's count stands
    let t = twin(&[1, 2, 3, 14, 30, 2, 3, 14], &chain, 1, 9, LookupMode::LookRoot, 16);
    assert_eq!((t.n, t.used, t.valid), (3, false, 1));
    // the rows at a cut chain may be capped
    let t = lookup_twin(&seq, &chain, 2, 2, 9, LookupMode::LookCut, 16, 2, 4, 3);
    assert_eq!(t.ids, [14, 15, 16, 17, 18, 18, 18, 18, 18]);
    assert_eq!(t.valid, 5);
    // the first step's "every row" count is a whole block
    let t = twin(&seq, &chain, GATE_ALL_ROWS as u64, 9, LookupMode::LookRoot, 16);
    assert_eq!(t.valid, 5);
}

#[test]
fn the_lookup_twin_never_matches_or_proposes_an_image_position() {
    // two image spans (-1) followed by the same text: the key may not match across a span
    let seq = [1, -1, -1, 5, 6, 40, 2, -1, -1, 5, 6];
    let t = twin(&seq, &[6, 7], 1, 6, LookupMode::LookRoot, 16);
    // "5 6" matches (2 tokens), never "-1 -1 5 6"
    assert_eq!((t.n, t.p), (2, 4));
    assert!(!t.used); // below the branch minimum
    let t = lookup_twin(&seq, &[6, 7], 1, 1, 6, LookupMode::LookRoot, 16, 2, 2, 0);
    assert!(t.used);
    // what followed: 40 2, then an image position: the rows stop there
    assert_eq!(t.ids, [6, 40, 2, 2, 2, 2]);
    assert_eq!(t.valid, 3);
    // a continuation that starts with an image position is not laid out at all
    let seq = [3, 4, 5, 6, -1, -1, 8, 3, 4, 5, 6];
    let t = lookup_twin(&seq, &[6, 7], 1, 1, 5, LookupMode::LookRoot, 16, 2, 2, 0);
    assert_eq!((t.n, t.used), (4, false));
    assert_eq!(t.ids, [6, 7, 7, 7, 7]);
    assert_eq!(t.valid, 1);
}

    #[test]
fn step_graph_with_drafter_shares_caches_between_context_and_block() {
    let spec = target_27b();
    let dc = DSpineCfg::from_json(CFG_27B).unwrap();
    let gb = super::build_spec_step_graph(&spec, 4096, 1, 8, 16, Some(&dc), &[]);
    // the sampled family: same trunk and drafter, the sampler and the coupled walk instead
    // of the argmax and the greedy walk; the greedy graph is untouched by its existence
    let gs =
        super::build_spec_step_graph_as(&spec, 4096, 1, 8, 16, Some(&dc), &[], true);
    let guids = |g: &GraphBuilder| -> Vec<String> {
        g.node_io_views()
            .iter()
            .map(|n| n.guid.to_string())
            .collect()
    };
    let (gg, sg) = (guids(&gb), guids(&gs));
    assert!(
        gg.iter().any(|g| g == "argmax_fwd_bf16") && gg.iter().any(|g| g == "gaudium_df_walk")
    );
    assert!(!gg
        .iter()
        .any(|g| g.starts_with("gaudium_samp_") || g == "gaudium_ds_cwalk"));
    assert!(!sg
        .iter()
        .any(|g| g == "argmax_fwd_bf16" || g == "gaudium_df_walk"));
    assert_eq!(sg.iter().filter(|g| *g == "gaudium_ds_cwalk").count(), 1);
    assert_eq!(sg.iter().filter(|g| *g == "gaudium_samp_gumbel").count(), 1);
    assert_eq!(sg.iter().filter(|g| *g == "gaudium_accept_t").count(), 1);
    let ss = gs.persistent_tensor_specs();
    let sdims = |n: &str| ss.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    assert_eq!(sdims("blk_cwcs"), Some(vec![64, 15]));
    assert_eq!(sdims("tokens"), Some(vec![1, 8]));
    assert_eq!(sdims("samp_i"), Some(vec![8]));
    let cw = gs.node_io_views();
    let cw = cw.iter().find(|n| n.guid == "gaudium_ds_cwalk").unwrap();
    assert_eq!(cw.inputs[5].name, "cursor_out");
    assert_eq!(cw.inputs[2].name, "D4_brms");
    let specs = gb.persistent_tensor_specs();
    let count = |n: &str| specs.iter().filter(|t| t.0 == n).count();
    // one tensor per cache: written by the context pass, read by the block pass
    assert_eq!(count("D0_kcache"), 1);
    assert_eq!(count("D4_vcache"), 1);
    assert_eq!(count("W_lm"), 1);
    let dims = |n: &str| specs.iter().find(|t| t.0 == n).map(|t| t.2.clone());
    assert_eq!(dims("next_ids"), Some(vec![16]));
    assert_eq!(dims("ctx_cat"), Some(vec![5 * 5120, 8]));
    assert_eq!(dims("blk_scores"), Some(vec![16, 16, 15]));
    assert_eq!(dims("ds_TSV"), Some(vec![1024, 248320]));
    assert_eq!(dims("rope128_c"), Some(vec![128, 4096 + ROPE_PAD]));
    assert_eq!(dims("D0_Pc"), Some(vec![4096, 64, 8]));
}

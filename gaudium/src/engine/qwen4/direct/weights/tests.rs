//! Tests of the loader of the BF16 weights.

use super::*;
use crate::engine::direct_load::packing::run;
use crate::engine::direct_load::UPLOAD_CHUNK;
use crate::engine::qwen4::tests::spec_35b;
use g2cf_exec::arena::CACHE_LINE;
use std::collections::BTreeSet;

fn backing(plan: &DecodePlan) -> (Span, Span) {
    (
        Arena::hbm(0x1001_6000_0000_0000, plan.storage.bytes())
            .unwrap()
            .backing(),
        Arena::sram(SRAM_BYTES).unwrap().backing(),
    )
}

#[test]
fn physical_weights_exclude_all_non_parameter_storage() {
    let plan = DecodePlan::resident(&spec_35b()).unwrap().0;
    let (hbm, sram) = backing(&plan);
    let bindings = plan.bind_storage(hbm).unwrap();
    let mut names = BTreeSet::new();
    let mut bytes = 0;
    for name in plan.storage.weight_names() {
        assert!(names.insert(name));
        let s = bindings.tensor(name, false).unwrap();
        assert!(hbm.contains(s));
        assert!(crate::engine::qwen4::is_q4_weight_or_table(name));
        bytes += s.bytes().next_multiple_of(CACHE_LINE);
    }
    assert_eq!(bytes, plan.storage.weights);
    for (name, &s) in &plan.hot {
        assert!(sram.contains(s));
        assert!(names.insert(name));
    }
    for required in [
        "W_lm",
        "embed_table",
        "rope_c",
        "rope_s",
        "zero_slot",
        "L1_ple_conv_w",
    ] {
        assert!(names.contains(required));
    }
    for t in &plan.tiles {
        assert!(names.contains(t.weight.as_str()));
        if let Some((_, other)) = &t.second {
            assert!(!names.contains(other.as_str()));
        }
    }
    for layer in 0..40 {
        for key in ["EW12", "EW3"] {
            assert!(names.contains(format!("L{layer}_{key}").as_str()));
        }
    }
}

#[test]
fn grouped_transpose_matches_both_expert_packers_bit_for_bit() {
    let plan = DecodePlan::resident(&spec_35b()).unwrap().0;
    for key in ["L0_EW12", "L0_EW3"] {
        let tile = plan.tiles.iter().find(|t| t.weight == key).unwrap();
        let (k, n) = (
            tile.input.bytes() as usize / 2,
            tile.output.bytes() as usize / 2,
        );
        let mut src = vec![0u8; k * n * 2];
        for (i, x) in src.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            *x = (i as u16 ^ (i >> 16) as u16).to_le_bytes();
        }
        let mut out = vec![0u8; src.len()];
        Bank { k, n, count: 1, code: 2 }.rows(&src, 0, &mut out);
        assert_eq!(out, tile.pack(&src, None).unwrap());
    }
}

#[test]
fn invalid_mappings_and_incomplete_plans_fail_before_writing() {
    assert_eq!(tensor_bytes(2, &[256, 1024, 2048]), Some(1 << 30));
    assert_eq!(tensor_bytes(2, &[u64::MAX, 2]), None);
    let spec = spec_35b();
    let mut plan = DecodePlan::resident(&spec).unwrap().0;
    let store = SafetensorsStore::empty();
    let (hbm, sram) = backing(&plan);
    let fail = |p: &DecodePlan, h, s| {
        run(1, |link| stream(p, false, &store, &spec, [h, s], link), |_, _| panic!("unexpected upload")).unwrap_err().to_string()
    };
    assert!(fail(&plan, hbm, hbm).contains("SRAM"));
    let short = hbm.subspan(0, 1).unwrap();
    assert_eq!(
        fail(&plan, short, sram),
        plan.bind_storage(short).err().unwrap()
    );
    plan.tiles.retain(|t| t.weight != "W_lm");
    assert!(fail(&plan, hbm, sram).contains("plan does not match"));
}

/// FP8 tensors pass only from a checkpoint that says it has them, and one without stacked experts
/// leaves them to the shared packer.
#[test]
fn an_fp8_checkpoint_is_read_as_what_it_declares() {
    let name = "model.language_model.layers.0.mlp.experts.0.gate_proj.weight";
    let head = format!(r#"{{"{name}":{{"dtype":"F8_E4M3","shape":[2,4],"data_offsets":[0,8]}}}}"#);
    let dir = crate::engine::test_dir::TestDir::new("q4_direct_native");
    let file = [&(head.len() as u64).to_le_bytes()[..], head.as_bytes(), &[0x38; 8]].concat();
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
    let store = SafetensorsStore::open(&*dir).unwrap();
    let bf16 = spec_35b();
    let native = ModelSpec { fp8_quantized: true, ..bf16.clone() };
    let refusal = check_store(&store, &bf16).unwrap_err().to_string();
    assert!(refusal.contains("unsupported direct checkpoint dtype F8_E4M3"), "{refusal}");
    check_store(&store, &native).unwrap();
    assert!(expert_bank(&store, &native, "L0_EW12").unwrap().is_none());
    assert!(expert_bank(&store, &bf16, "L0_EW12").is_err());
}

#[test]
#[ignore = "set MODEL to the BF16 Qwen4-35B-A3B directory to stream the full checkpoint on the host"]
fn full_checkpoint() -> Result<()> {
    let dir = std::path::PathBuf::from(std::env::var_os("MODEL").ok_or("MODEL required")?);
    let mut spec = ModelSpec::from_config_file(dir.join("config.json"))?;
    spec.moe_routed = true;
    let plan = DecodePlan::resident(&spec)?.0;
    let store = SafetensorsStore::open(dir)?;
    let (hbm, sram) = backing(&plan);
    let bindings = plan.bind_storage(hbm)?;
    let mut written = BTreeMap::<String, u64>::new();
    let mut chunks = 0;
    let ext = ExtPacker::new(&store, &spec, Default::default(), None);
    let mut packer = Qwen4Packer::new(&store, &spec);
    packer.base.ext = Some(&ext);
    let (cos, sin) = packer.build_rope_tables(KV_CHUNK as usize).unwrap();
    run(8, |link| stream(&plan, false, &store, &spec, [hbm, sram], link), |piece, data| {
        let (name, part) = (&*piece.name, piece.part);
        let bank = bindings.tensor(name, false)?;
        assert!(bank.contains(piece.whole) && data.len() <= UPLOAD_CHUNK);
        let next = written.entry(name.to_owned()).or_default();
        assert_eq!(part, bank.subspan(*next, data.len() as u64)?);
        match name {
            "zero_slot" => assert_eq!(data, [0; 4]),
            "rope_c" => assert_eq!(data, cos),
            "rope_s" => assert_eq!(data, sin),
            "embed_table" => {
                let src = packer.pack_weight(name)?;
                assert!(data == &src[*next as usize..][..data.len()]);
            }
            // (a bank of several tiles comes tile by tile, one of a single tile in pieces)
            "L0_W_gate" | "L3_W_k" | "L0_W_qkvz" | "L0_W_ba" | "L0_ahc_W_inj" | "L0_W_o"
            | "W_lm" if *next == 0 || piece.whole != bank => {
                let tile = plan
                    .tiles
                    .iter()
                    .find(|t| t.weight == name && t.column * t.input.bytes() == *next)
                    .unwrap();
                let src = packer.pack_weight(name)?;
                let second = tile
                    .second
                    .as_ref()
                    .map(|(_, n)| packer.pack_weight(n))
                    .transpose()?;
                assert!(
                    data == &tile.pack(&src, second.as_deref())?[..data.len()],
                    "wrong tile for {name} at byte {next}"
                );
            }
            _ => {}
        }
        if let Some((_, "EW12" | "EW3")) = split_layer(name) {
            let source = expert_bank(&store, &spec, name)?.ok_or("stacked experts")?;
            let k = if name.ends_with("EW12") { 2048 } else { 512 };
            let n = if name.ends_with("EW12") { 1024 } else { 2048 };
            for (e, data) in data.chunks_exact(2 * n * k).enumerate() {
                for (r, c) in [(0, 0), (n / 2, k / 2 - 1), (n - 1, k - 1)] {
                    let j = *next as usize + 2 * ((e * n + r) * k + c);
                    assert_eq!(&data[2 * (c * n + r)..][..2], &source[j..][..2]);
                }
            }
        }
        *next += part.bytes();
        chunks += 1;
        Ok(())
    })?;
    let mut totals = [0; 2];
    for name in plan
        .storage
        .weight_names()
        .chain(plan.hot.keys().map(String::as_str))
    {
        let bytes = bindings.tensor(name, false)?.bytes();
        assert_eq!(written[name], bytes);
        totals[usize::from(plan.hot.contains_key(name))] += bytes;
    }
    eprintln!(
        "{} weights, {chunks} bounded uploads, HBM/SRAM bytes {totals:?}",
        written.len()
    );
    Ok(())
}

#[test]
fn fp8_requests_fail_before_staging() {
    assert!(fp8_unsupported(&spec_35b()).is_ok());
    for set in [
        |s: &mut ModelSpec| s.fp8_weights = true,
        |s: &mut ModelSpec| s.fp8_moe_experts = true,
        |s: &mut ModelSpec| s.fp8_quantized = true,
        |s: &mut ModelSpec| s.lm_head = crate::engine::lm_head::LmHeadPrecision::Fp8,
    ] {
        let mut spec = spec_35b();
        set(&mut spec);
        let e = fp8_unsupported(&spec).unwrap_err().to_string();
        assert!(e.contains("FP8"), "{e}");
    }
}

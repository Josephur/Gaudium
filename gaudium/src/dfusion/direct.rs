//! Which Direct loads can run DFusion, and with which block sizes.
//!
//! Direct runners own the verifier and their supported block sizes. The
//! checkpoint binds the target, optional drafter, numerical path and vocabulary.
use super::{Backend, Options};
use crate::{
    engine::{qwen3::spec::SpecMethod, EngineConfig},
    model_spec::ModelFamily,
};

// TODO(rusty-bends-overhaul): every selected width fits the runner's verified
// block, including its anchor. Adaptive widths use a reproducible fixed exam.
fn width(family: ModelFamily, seed: bool, widths: &[u64]) -> Result<u64, String> {
    use ModelFamily::*;
    match (family, seed, widths) {
        (Qwen4Moe, _, []) => Ok(7),
        (Qwen4Moe, _, [k @ (1 | 3 | 7)]) => Ok(*k),
        (MuseGlimmer, _, [] | [15]) => Ok(15),
        (Qwen35Dense, true, []) => Ok(7),
        (Qwen35Dense, true, [k @ (7 | 15)]) => Ok(*k),
        (Qwen3, ..) => Err("DFusion does not learn on Direct Qwen3 yet. Use a DSpine drafter or none".into()),
        _ => Err(format!(
            "DFusion: unsupported Direct {} width {widths:?} for {family:?}",
            if seed { "seed" } else { "block drafter" }
        )),
    }
}

pub(super) fn admit(o: &mut Options, cfg: &EngineConfig) -> Result<Backend, String> {
    let spec = cfg.spec.as_ref().ok_or("missing Direct DFusion verifier")?;
    let model = crate::engine::model_spec(&cfg.model_dir)?;
    if cfg.lanes != 1 || !cfg.model_dir.is_dir() || cfg.step.draft_lookup.unwrap_or(0) != 0 {
        return Err("Direct DFusion needs a single checkpoint directory and one verifier lane without lookup rows".into());
    }
    let seed = matches!(spec.method, SpecMethod::DFusion);
    let k = width(model.family, seed, &spec.draft_k)?;
    // The target's own engine settles the weight formats, so a head learns over each it loads.
    // TODO(rusty-bends-overhaul): no format its engine refuses is admitted here. The binding of the
    // saved head names the format, so a head learned over one never resumes over another.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    match model.family {
        ModelFamily::Qwen35Dense => {
            if crate::engine::qwen3::direct::seed_width(cfg)? != k {
                return Err("DFusion and Direct seed verifier widths differ".into());
            }
        }
        ModelFamily::MuseGlimmer => {
            crate::engine::muse_glimmer::direct::descriptor(cfg)?;
        }
        ModelFamily::Qwen4Moe => {
            if !crate::engine::mme_moe::v2_model(&model)
                || !(4096..=1_048_576).contains(&cfg.max_ctx)
                || !cfg.max_ctx.is_multiple_of(4096)
            {
                return Err("DFusion needs the Direct Qwen4-35B target and a context of 1..=256 whole 4096-token chunks".into());
            }
            crate::engine::qwen4::direct::resolve_formats(cfg, &mut model.clone())?;
        }
        _ => return Err("unsupported Direct DFusion family".into()),
    }
    if let SpecMethod::DFlash2 { draft_model } = &spec.method {
        let text = std::fs::read_to_string(draft_model.join("config.json"))
            .map_err(|e| format!("DFusion draft configuration: {e}"))?;
        if model.family == ModelFamily::Qwen4Moe {
            crate::engine::qwen3::spec::dflash2::DFlash2Cfg::from_json(&text)?
                .check_target(&model)?;
        } else {
            let json = crate::json::parse_json(&text).map_err(|e| e.to_string())?;
            let value = |key: &str| json.get(key).and_then(|n| n.as_u64());
            if value("vocab_size") != Some(model.vocab)
                || value("hidden_size") != Some(model.hidden)
                || value("num_target_layers") != Some(model.n_layers)
                || json
                    .get("dflash_config")
                    .and_then(|d| d.get("block_size"))
                    .and_then(|n| n.as_u64())
                    != Some(k + 1)
            {
                return Err("DFusion needs the matching Muse Glimmer DFlash2 assistant".into());
            }
        }
    } else if !seed {
        return Err("unsupported Direct DFusion proposal source".into());
    }
    o.set_width(&[k])?;
    o.seed_can_skip = seed;
    Ok(if seed {
        Backend::Seed
    } else {
        Backend::DFlash2
    })
}

/// Batch owners have no verifier. Bind their labels to the same seed a
/// single-lane owner will validate, never a fictional batched drafter.
pub(super) fn admit_lanes(o: &mut Options, cfg: &EngineConfig) -> Result<Backend, String> {
    let model = crate::engine::model_spec(&cfg.model_dir)?;
    // The standalone batch tools can also run the K=0 owner with one lane.
    if !(1..=64).contains(&cfg.lanes)
        || !matches!(cfg.kv_dtype, crate::verified::KvDtype::KvBf16)
        || !matches!(cfg.lm_head, crate::engine::lm_head::LmHeadPrecision::Bf16)
        || cfg.spec.is_some()
    {
        return Err("Direct lane training requires BF16 K/V and head and lanes running K=0".into());
    }
    let k = width(model.family, true, &[])?;
    // (the weight formats are the engine's to settle, as for one lane)
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    match model.family {
        ModelFamily::Qwen35Dense => {
            crate::engine::qwen3::direct::qualify_target(model, cfg, "lane teacher")?;
        }
        ModelFamily::Qwen4Moe if crate::engine::mme_moe::v2_model(&model) => {
            crate::engine::qwen4::direct::resolve_formats(cfg, &mut model.clone())?;
        }
        ModelFamily::MuseGlimmer => {
            crate::engine::muse_glimmer::direct::descriptor(cfg)?;
        }
        _ => return Err("unsupported Direct lane teacher".into()),
    }
    o.set_width(&[k])?;
    // Share the single-lane verifier's evaluation signature on resume.
    o.seed_can_skip = true;
    Ok(Backend::Seed)
}

#[cfg(test)]
mod tests {
    use super::{width, ModelFamily::*};

    #[test]
    fn every_direct_target_has_a_seed_and_an_unambiguous_verifier() {
        for (family, default) in [(Qwen35Dense, 7), (Qwen4Moe, 7), (MuseGlimmer, 15)] {
            assert_eq!(width(family, true, &[]), Ok(default));
            for invalid in [&[0][..], &[2], &[32], &[u64::MAX], &[1, 7]] {
                assert!(width(family, true, invalid).is_err());
            }
        }
        for k in [1, 3, 7] {
            assert_eq!(width(Qwen4Moe, false, &[k]), Ok(k));
            assert_eq!(width(Qwen4Moe, true, &[k]), Ok(k));
        }
        assert_eq!(width(MuseGlimmer, false, &[15]), Ok(15));
        assert!(width(MuseGlimmer, true, &[7]).is_err());
        assert!(width(Qwen35Dense, false, &[7]).is_err());
        assert!(width(Qwen4Moe, false, &[15]).is_err());
        assert!(width(Qwen3, true, &[]).is_err());
    }

    /// A single lane with a seed and the K=0 lanes that teach it take each weight format the
    /// Qwen4 engine loads, and refuse with its words what it refuses.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn a_qwen4_head_learns_over_the_formats_its_engine_loads() {
        use crate::engine::{
            fp8_graph::WeightPrecision::*,
            lm_head::LmHeadPrecision,
            qwen3::spec::{SpecConfig, SpecMethod},
            qwen4::direct::fp8_request,
        };
        let dir =
            std::env::temp_dir().join(format!("gaudium_dfusion_formats_{}", std::process::id()));
        let mut one = fp8_request(&dir);
        let act = one.fp8_act.take();
        (one.max_ctx, one.lanes) = (4096, 1);
        one.spec = Some(SpecConfig {
            method: SpecMethod::DFusion,
            draft_k: vec![],
        });
        let mut lanes = one.clone();
        (lanes.lanes, lanes.spec) = (8, None);
        let ask = |cfg: &super::EngineConfig| {
            let mut args = crate::dfusion::Arguments::default();
            args.set("--dfusion-file", dir.join("head.bin").display().to_string())
                .unwrap();
            let mut options = args.finish().unwrap().unwrap();
            crate::dfusion::runtime::admit(&mut options, cfg)
                .map(|kind| (kind.id(), options.width, options.seed_can_skip))
        };
        for cfg in [&mut one, &mut lanes] {
            for precision in [Auto, Bf16, Fp8, Fp8All, HybridMoeFp8] {
                cfg.precision = precision;
                cfg.fp8_act = act
                    .clone()
                    .filter(|_| matches!(precision, Fp8 | Fp8All | HybridMoeFp8));
                assert_eq!(
                    ask(cfg),
                    Ok(("seed", Some(7), true)),
                    "{precision:?}, {} lanes",
                    cfg.lanes
                );
            }
            // (a BF16 load does not read a table, FP8 dense weights need one)
            for (precision, table, why) in [
                (Bf16, act.clone(), "activation scales"),
                (Fp8All, None, "activation-scale table"),
            ] {
                (cfg.precision, cfg.fp8_act) = (precision, table);
                assert!(ask(cfg).unwrap_err().contains(why), "{:?}", ask(cfg));
            }
            (cfg.precision, cfg.fp8_act, cfg.lm_head) = (Fp8All, act.clone(), LmHeadPrecision::Fp8);
            assert!(ask(cfg).is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

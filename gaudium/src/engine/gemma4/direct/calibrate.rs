//! `--fp8-calibrate --g4-direct`: the activation scales of an FP8 load, measured over prompts read
//! with the BF16 matrices. The sites and the table are those of the graph path
//! ([`ActCalibrator`]), so a table made by either serves both.
use super::engine::{admit, card_bytes};
use super::plan::TILE;
use super::runtime::{Beside, Builder, Resident};
use crate::engine::direct_owner::Owner;
use crate::engine::fp8_graph::{ActCalibrator, WeightPrecision};
use crate::engine::EngineConfig;
use crate::fp8::ActScale;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

type Reply<T> = std::result::Result<T, String>;

/// Measures the scales over `prompts`. Every prompt is checked before the card is asked for.
pub fn calibrate(cfg: &EngineConfig, h6: &Path, prompts: &[Vec<i32>]) -> Reply<BTreeMap<String, ActScale>> {
    let mut cfg = cfg.clone();
    (cfg.precision, cfg.fp8_calibrate, cfg.prefix_slots) = (WeightPrecision::Bf16, false, 0);
    let adm = admit(&cfg, card_bytes(), false)?;
    let prompts = prompts.iter().map(|p| super::worker::check_prompt(p, adm.ctx as usize, adm.d.vocab as usize)).collect::<Reply<Vec<_>>>()?;
    if prompts.is_empty() {
        return Err("a calibration needs a prompt".into());
    }
    crate::signals::register_direct()?;
    let mut owner = Owner::open(&cfg.model_dir, 1, &adm.report, None)?;
    let beside = Beside { bytes: adm.kept.bytes() + adm.tap_bytes, ..Default::default() };
    let mut res = Resident::open(&adm.spec, &adm.d, &cfg.model_dir, &cfg.kernels_dir, h6, adm.ctx, beside, &owner.live, &owner.lease).map_err(|e| format!("Gemma 4 Direct load: {e}"))?;
    let measured = measure(&mut res, &mut owner, &cfg.kernels_dir, &prompts);
    let closed = res.close().map_err(|e| format!("close: {e}"));
    owner.live.set_phase("idle", "closed");
    closed.and(measured)
}

fn measure(res: &mut Resident, owner: &mut Owner, kernels: &Path, prompts: &[Vec<u32>]) -> Reply<BTreeMap<String, ActScale>> {
    let first: Builder<'_> = Box::new(|e, p, b| e.embed(p, b, 0, &e.l.tile[0], TILE));
    let mut embed = res.probes(kernels, vec![("first layer input".into(), first)]).map_err(|e| e.to_string())?;
    let (embed, _) = embed.pop().ok_or("no input program")?;
    let mut cal = ActCalibrator::new();
    let run = prompts.iter().try_for_each(|ids| {
        let started = Instant::now();
        owner.admit(0, ids.len());
        let seen = res.observe(ids, &embed, &owner.lease, &mut |l, site, raw| cal.observe_bytes(&format!("L{l}_{site}"), raw));
        owner.advanced(0, ids.len(), started.elapsed());
        owner.retire(0);
        seen.map_err(|e| format!("calibration: {e}"))
    });
    res.release(embed).map_err(|e| e.to_string())?;
    run?;
    match cal.non_finite_site() {
        Some(site) => Err(format!("site {site} held a NaN or infinite activation")),
        None => Ok(cal.table()),
    }
}

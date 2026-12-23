//! `--fp8-calibrate --g4-direct`: the activation scales of an FP8 load, measured over prompts read
//! with the BF16 matrices ([`crate::engine::direct_calibrate`]). The sites and the table are those
//! of the graph path, so a table made by either serves both.
use super::engine::{admit, card_bytes};
use super::plan::{prompt_layers, TILE};
use super::runtime::{Beside, Builder, Resident};
use crate::engine::direct_calibrate::Calibration;
use crate::engine::direct_owner::Owner;
use crate::engine::fp8_graph::{ActCalibrator, MeasuresScales, WeightPrecision};
use crate::engine::{EngineConfig, GenReport};
use g2cf_exec::runtime::dag::PreparedDag;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::Instant;

type Reply<T> = std::result::Result<T, String>;

/// A load that measures its prompts and generates nothing. The session is declared before the
/// owner, so the card grant outlives its last drain.
struct Measure {
    /// Taken when the load closes.
    res: Option<Resident>,
    /// The first layer's input alone: that layer's own program writes the next one's over it.
    embed: Option<PreparedDag>,
    owner: Owner,
    cal: Calibration,
    ctx: usize,
    vocab: usize,
}

/// Opens the calibration load `cfg` asks for.
pub fn calibrate(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn MeasuresScales>> {
    let cal = Calibration::of(cfg, false)?.ok_or("a calibration load without --fp8-calibrate")?;
    let mut cfg = cfg.clone();
    (cfg.precision, cfg.fp8_calibrate, cfg.prefix_slots) = (WeightPrecision::Bf16, false, 0);
    let adm = admit(&cfg, card_bytes(), false)?;
    if prompt_layers(&adm.d) < adm.d.n_layers {
        return Err("Gemma 4 Direct does not measure the activation scales of a model with shared-key layers (the E sizes) yet: its prompt tiles leave them out".into());
    }
    crate::signals::register_direct()?;
    let owner = Owner::open(&cfg.model_dir, 1, &adm.report, None)?;
    let beside = Beside { bytes: adm.beside_bytes(), ..Default::default() };
    let res = Resident::open(&adm.spec, &adm.d, &cfg.model_dir, &cfg.kernels_dir, h6, adm.ctx, beside, &owner.live, &owner.lease).map_err(|e| format!("Gemma 4 Direct load: {e}"))?;
    let mut m = Measure { res: Some(res), embed: None, owner, cal, ctx: adm.ctx as usize, vocab: adm.d.vocab as usize };
    let first: Builder<'_> = Box::new(|e, p, b| e.embed(p, b, 0, &e.l.tile[0], TILE));
    let res = m.res.as_mut().ok_or("the load is closed")?;
    let made = res.probes(&cfg.kernels_dir, vec![("first layer input".into(), first)]).map_err(|e| e.to_string())?;
    m.embed = made.into_iter().next().map(|(p, _)| p);
    m.owner.live.set_phase("idle", "ready");
    Ok(Box::new(m))
}

impl MeasuresScales for Measure {
    fn measure(&mut self, prompt: &[i32], cancel: &AtomicBool) -> Reply<GenReport> {
        let ids = super::worker::check_prompt(prompt, self.ctx, self.vocab)?;
        let Self { res, embed, owner, cal, .. } = self;
        let (res, embed) = res.as_mut().zip(embed.as_ref()).ok_or("the load is closed")?;
        let started = Instant::now();
        owner.admit(0, ids.len());
        let read = cal.run(&ids, TILE as usize, cancel, |tokens, at| {
            res.observe(tokens, at, embed, &owner.lease, cal).map_err(|e| e.to_string())?;
            owner.advanced(0, at + tokens.len(), started.elapsed());
            Ok(())
        });
        owner.retire(0);
        read
    }

    fn measured(&self) -> Option<ActCalibrator> {
        Some(self.cal.measured())
    }
}

impl Drop for Measure {
    fn drop(&mut self) {
        let Some(mut res) = self.res.take() else { return };
        let released = self.embed.take().map_or(Ok(()), |p| res.release(p));
        if let Err(e) = released.and(res.close()) {
            eprintln!("[gaudium] Gemma 4 Direct calibration close: {e}");
        }
        self.owner.live.set_phase("idle", "closed");
    }
}

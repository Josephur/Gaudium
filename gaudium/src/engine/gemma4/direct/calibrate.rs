//! `--fp8-calibrate --g4-direct`: the activation scales of an FP8 load, measured over prompts read
//! with the BF16 matrices ([`crate::engine::direct_calibrate`]). The sites and the table are those
//! of the graph path, so a table made by either serves both.
use super::engine::{admit, card_bytes};
use super::plan::TILE;
use super::runtime::{Beside, Resident, Result};
use crate::engine::direct_calibrate::Calibration;
use crate::engine::direct_close::{both, keep_closed, Teardown};
use crate::engine::direct_load::WeightFiles;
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
    /// The programs of [`Resident::observers`].
    own: Vec<PreparedDag>,
    owner: Owner,
    cal: Calibration,
    ctx: usize,
    vocab: usize,
    teardown: Teardown,
}

/// The HBM bytes [`calibrate`] reserves for `cfg`, checked against `usable` (`direct_hbm::limit_of`).
/// Runs under clean standalone child NIC options (matching `gaudium --fp8-calibrate`), so serving
/// `--observatory` / `--context-radar` / `--mind-reader` / `--steer` flags never leak into
/// calibration preflight.
// TODO(rusty-bends-overhaul): matches the standalone BF16 load `calibrate` admits, before opening any card.
pub(crate) fn calibration_bytes(cfg: &EngineConfig, usable: Option<u64>) -> Reply<u64> {
    let _ = Calibration::of(cfg, false)?.ok_or("a calibration load without --fp8-calibrate")?;
    let mut cfg = cfg.clone();
    (cfg.precision, cfg.fp8_calibrate, cfg.prefix_slots) = (WeightPrecision::Bf16, false, 0);
    (cfg.probes_file, cfg.steer_file) = (None, None);
    crate::nic::options::planned_apart(|| {
        crate::nic::options::without_options(|| {
            crate::nic::options::set_several_models(false);
            Ok(admit(&cfg, usable, false)?.total)
        })
    })
}

/// Opens the calibration load `cfg` asks for.
pub fn calibrate(cfg: &EngineConfig, h6: &Path) -> Reply<Box<dyn MeasuresScales>> {
    let cal = Calibration::of(cfg, false)?.ok_or("a calibration load without --fp8-calibrate")?;
    let mut cfg = cfg.clone();
    (cfg.precision, cfg.fp8_calibrate, cfg.prefix_slots) = (WeightPrecision::Bf16, false, 0);
    let adm = admit(&cfg, card_bytes(), false)?;
    adm.check_host([])?;
    crate::signals::register_direct()?;
    let files = WeightFiles::open(&cfg.model_dir, [])?;
    let owner = Owner::open(&cfg.model_dir, 1, &adm.report, None)?;
    let beside = Beside { bytes: adm.beside_bytes(), ..Default::default() };
    let res = Resident::open(&adm.spec, &adm.d, &cfg.model_dir, &files, &cfg.kernels_dir, h6, adm.ctx, beside, &owner.live, &owner.lease).map_err(|e| format!("Gemma 4 Direct load: {e}"))?;
    let mut m = Measure { res: Some(res), own: vec![], owner, cal, ctx: adm.ctx as usize, vocab: adm.d.vocab as usize, teardown: Teardown::default() };
    let res = m.res.as_mut().ok_or("the load is closed")?;
    let made = res.probes(&cfg.kernels_dir, Resident::observers(&adm.d, res.layout.chunks()));
    let made = made.map_err(|e| format!("Gemma 4 Direct calibration at a context of {} (--max-ctx needs no more than the longest prompt): {e}", adm.ctx))?;
    m.own = made.into_iter().map(|(p, _)| p).collect();
    m.owner.live.set_phase("idle", "ready");
    Ok(Box::new(m))
}

impl MeasuresScales for Measure {
    fn measure(&mut self, prompt: &[i32], cancel: &AtomicBool) -> Reply<GenReport> {
        let ids = super::worker::check_prompt(prompt, self.ctx, self.vocab)?;
        let Self { res, own, owner, cal, .. } = self;
        let res = res.as_mut().ok_or("the load is closed")?;
        let started = Instant::now();
        owner.admit(0, ids.len());
        let read = cal.run(&ids, TILE as usize, cancel, |tokens, at| {
            res.observe(tokens, at, own, &owner.lease, cal).map_err(|e| e.to_string())?;
            owner.advanced(0, at + tokens.len(), started.elapsed());
            Ok(())
        });
        owner.retire(0);
        read
    }

    fn measured(&self) -> Option<ActCalibrator> {
        Some(self.cal.measured())
    }

    fn teardown_status(&self) -> Option<Teardown> {
        Some(self.teardown.clone())
    }
}

/// Releases the programs `own` of `res` and then closes it, also behind a release that failed. Whatever
/// failed is noted in `teardown`.
// TODO(rusty-bends-overhaul): the close always runs, and `teardown` stays empty only if nothing failed.
fn end<R, P>(mut res: R, own: Vec<P>, mut release: impl FnMut(&mut R, P) -> Result<()>, close: impl FnOnce(R) -> Result<()>, teardown: &Teardown) {
    let released = own.into_iter().try_for_each(|p| release(&mut res, p));
    if let Err(e) = both(released, close(res)) {
        eprintln!("[gaudium] {}", keep_closed(teardown, format!("Gemma 4 Direct calibration close: {e}")));
    }
}

impl Drop for Measure {
    fn drop(&mut self) {
        let Some(res) = self.res.take() else { return };
        end(res, std::mem::take(&mut self.own), Resident::release, Resident::close, &self.teardown);
        self.owner.live.set_phase("idle", "closed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both steps run whichever fails, and the note that keeps a table from being written holds each error.
    #[test]
    fn a_failed_release_and_a_failed_close_are_both_told_once() {
        const RELEASE: &str = "release of program 1: completion timeout";
        const CLOSE: &str = "D2H did not drain";
        for (release, close, left) in [
            (None, None, None),
            (Some(RELEASE), None, Some(RELEASE.to_owned())),
            (None, Some(CLOSE), Some(CLOSE.to_owned())),
            (Some(RELEASE), Some(CLOSE), Some(format!("{RELEASE}; then {CLOSE}"))),
        ] {
            let ends = |failure: Option<&str>| failure.map_or(Ok(()), |e| Err(e.into()));
            let (mut ran, teardown) = (vec![], Teardown::default());
            end(
                &mut ran,
                vec![0, 1],
                |ran, p| {
                    ran.push(format!("release {p}"));
                    ends(release.filter(|_| p == 1))
                },
                |ran| {
                    ran.push("close".into());
                    ends(close)
                },
                &teardown,
            );
            assert_eq!(ran, ["release 0", "release 1", "close"]);
            assert_eq!(*teardown.lock().unwrap(), left.map(|e| format!("Gemma 4 Direct calibration close: {e}")));
        }
    }
}

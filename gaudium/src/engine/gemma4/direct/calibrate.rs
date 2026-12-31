//! `--fp8-calibrate --g4-direct`: the activation scales of an FP8 load, measured over prompts read
//! with the BF16 matrices ([`crate::engine::direct_calibrate`]).
use super::engine::{admit, Admitted};
use super::plan::TILE;
use super::runtime::{Beside, Resident, Result, Tapping};
use crate::engine::direct_calibrate::Calibration;
use crate::engine::direct_close::{both, keep_closed, release_and_close, Teardown};
use crate::engine::direct_load::WeightFiles;
use crate::engine::direct_owner::Owner;
use crate::engine::fp8_graph::{ActCalibrator, MeasuresScales, WeightPrecision};
use crate::engine::{EngineConfig, GenReport};
use g2cf_exec::runtime::dag::PreparedDag;
use std::io::Write;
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
// TODO(proof #1217): matches the standalone BF16 load `calibrate` admits, before opening any card.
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

/// The calibration `cfg` asks for, the load it measures and what that load is: its refusal, before a card
/// is asked for. `card`: the bytes it may plan, where they are known.
fn admitted(cfg: &EngineConfig, card: Option<u64>) -> Reply<(Calibration, EngineConfig, Admitted)> {
    let cal = Calibration::of(cfg, false)?.ok_or("a calibration load without --fp8-calibrate")?;
    let cfg = EngineConfig { precision: WeightPrecision::Bf16, fp8_calibrate: false, prefix_slots: 0, ..cfg.clone() };
    let adm = admit(&cfg, card, false)?;
    Ok((cal, cfg, adm))
}

/// What [`calibrate`] refuses of `cfg` before it asks for the card.
pub(crate) fn admit_calibration(cfg: &EngineConfig) -> Reply<()> {
    admitted(cfg, crate::engine::direct_hbm::limit_if_told(cfg)).map(drop)
}

/// Opens the calibration load `cfg` asks for, through the staged profile this process was started on (`nic`)
/// where there is one.
pub fn calibrate(cfg: &EngineConfig, h6: &Path, nic: Option<&Path>) -> Reply<Box<dyn MeasuresScales>> {
    crate::engine::direct_hbm::check_in_process_placement(cfg)?;
    let card = crate::engine::direct_hbm::limit_for(cfg)?;
    let (cal, cfg, adm) = admitted(cfg, Some(card))?;
    adm.check_host([])?;
    crate::signals::register_direct()?;
    let files = WeightFiles::open(&cfg.model_dir, [])?;
    let owner = Owner::open(&cfg.model_dir, 1, &adm.report, None)?;
    let tapping = nic.map(|profile| Tapping { profile, plan: None });
    let beside = Beside { bytes: adm.beside_bytes(), tapping, ..Default::default() };
    let res = Resident::open(&adm.spec, &adm.d, &cfg.model_dir, &files, &cfg.kernels_dir, h6, adm.ctx, beside, &owner.live, &owner.lease).map_err(|e| format!("Gemma 4 Direct load: {e}"))?;
    let mut m = Measure { res: Some(res), own: vec![], owner, cal, ctx: adm.ctx as usize, vocab: adm.d.vocab as usize, teardown: Teardown::default() };
    let res = m.res.as_mut().ok_or("the load is closed")?;
    let made = res.probes(&cfg.kernels_dir, Resident::observers(&adm.d, res.layout.chunks()));
    match made {
        Ok(made) => m.own = made.into_iter().map(|(p, _)| p).collect(),
        Err(e) => {
            let why = format!("Gemma 4 Direct calibration at a context of {} (--max-ctx needs no more than the longest prompt): {e}", adm.ctx);
            let teardown = m.teardown.clone();
            return Err(closed_behind(why, m, &teardown));
        }
    }
    if let Some(res) = m.res.as_ref() {
        crate::engine::mem_report::note_sram_peak(&m.owner.live, &res.session);
    }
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

/// The error `why` of a `load` that ends before anybody else can read its `teardown`: closes the load, and
/// tells a close that failed behind it.
// TODO(proof #1217): the load is closed before this returns, and a failed close never hides `why`.
fn closed_behind(why: String, load: impl Sized, teardown: &Teardown) -> String {
    drop(load);
    let close = teardown.lock().unwrap_or_else(|p| p.into_inner()).take().map_or(Ok(()), Err);
    both(Err::<(), _>(why), close).unwrap_err().to_string()
}

/// Record cleanup failures before attempting to report them during drop.
// TODO(proof #1217): release every observer and close once. Any failure prevents publication.
fn end<R, P>(
    res: R, own: Vec<P>, release: impl FnMut(&mut R, P) -> Result<()>, close: impl FnOnce(R) -> Result<()>,
    teardown: &Teardown, mut diagnostics: impl Write,
) {
    if let Err(e) = release_and_close([], res, own, release, close) {
        let why = keep_closed(teardown, format!("Gemma 4 Direct calibration close: {e}"));
        let _ = writeln!(diagnostics, "[gaudium] {why}");
    }
}

impl Drop for Measure {
    fn drop(&mut self) {
        let Some(res) = self.res.take() else { return };
        end(res, std::mem::take(&mut self.own), Resident::release, Resident::close, &self.teardown, std::io::stderr());
        self.owner.live.set_phase("idle", "closed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn every_observer_is_released_before_close_even_after_failures() {
        const FIRST: &str = "observer 0 timed out";
        const LAST: &str = "observer 2 still busy";
        const CLOSE: &str = "D2H did not drain";
        for (release, close, left) in [
            ([None; 3], None, None),
            ([Some(FIRST), None, None], None, Some(FIRST.to_owned())),
            ([None; 3], Some(CLOSE), Some(CLOSE.to_owned())),
            ([Some(FIRST), None, Some(LAST)], None, Some(format!("{FIRST}; then {LAST}"))),
            ([Some(FIRST), None, Some(LAST)], Some(CLOSE), Some(format!("{FIRST}; then {LAST}; then {CLOSE}"))),
            ([Some(FIRST); 3], Some(FIRST), Some(FIRST.to_owned())),
            // The resident close can repeat a cause and add another one.
            ([Some(FIRST), None, Some(LAST)], Some("observer 0 timed out; then D2H did not drain"), Some(format!("{FIRST}; then {LAST}; then {CLOSE}"))),
        ] {
            let ends = |failure: Option<&str>| failure.map_or(Ok(()), |e| Err(e.into()));
            let (mut ran, teardown) = (vec![], Teardown::default());
            // A short write followed by WriteZero must not panic during drop or hide a failure.
            let mut diagnostics = [0; 1];
            end(
                &mut ran,
                vec![0, 1, 2],
                |ran, p| {
                    ran.push(format!("release {p}"));
                    ends(release[p])
                },
                |ran| {
                    ran.push("close".into());
                    ends(close)
                },
                &teardown,
                &mut diagnostics[..],
            );
            assert_eq!(ran, ["release 0", "release 1", "release 2", "close"]);
            assert_eq!(diagnostics[0] != 0, left.is_some());
            assert_eq!(*teardown.lock().unwrap(), left.map(|e| format!("Gemma 4 Direct calibration close: {e}")));
        }
    }

    /// Probes that cannot be made end the load: their error comes first, and behind it a close that failed.
    #[test]
    fn failed_probes_and_a_failed_close_are_both_told() {
        struct Load<'a>(&'a Cell<u32>, Option<&'static str>, Teardown);
        impl Drop for Load<'_> {
            fn drop(&mut self) {
                let close = |ran: &Cell<u32>| {
                    ran.set(ran.get() + 1);
                    self.1.map_or(Ok(()), |e| Err(e.into()))
                };
                end(self.0, Vec::<()>::new(), |_, _| Ok(()), close, &self.2, std::io::sink());
            }
        }
        const PROBES: &str = "insufficient free shared HBM command pages";
        for (close, told) in [
            (None, PROBES.to_owned()),
            (Some("D2H did not drain"), format!("{PROBES}; then Gemma 4 Direct calibration close: D2H did not drain")),
        ] {
            let (closed, teardown) = (Cell::new(0), Teardown::default());
            assert_eq!(closed_behind(PROBES.into(), Load(&closed, close, teardown.clone()), &teardown), told);
            assert_eq!(closed.get(), 1);
        }
    }
}

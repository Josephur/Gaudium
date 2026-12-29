//! The FP8 calibration pass of the Direct engines: a prompt runs on the ordinary BF16 programs, and
//! the inputs of every layer's products are read back for the model's table of activation scales
//! ([`ActCalibrator`]).
//!
//! An engine gives where those inputs are after a program ([`Site`]) and how it reads one tile of a
//! prompt; admission, the walk over the prompt, the statistics and the report are here.
use super::{
    fp8_graph::ActCalibrator,
    EngineConfig, GenReport,
};
use crate::verified::KvDtype;
use g2cf_exec::{
    arena::Span,
    runtime::dag::{DagSession, ResidentBuffer},
};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, MutexGuard,
};
use std::time::Instant;

/// One input of an FP8 product: its name in the table, its features, and the rows a program left.
pub(crate) struct Site {
    pub name: String,
    pub width: u64,
    pub span: Span,
}

/// The statistics of a calibration load, shared by the engine and the thread that owns the card.
#[derive(Clone, Debug)]
pub(crate) struct Calibration(Arc<Mutex<ActCalibrator>>);

impl Calibration {
    /// The calibration of a load with FP8 or BF16 weights, where `cfg` asks for one.
    // TODO(rusty-bends-overhaul): a calibration measures BF16 weights and K/V, on one lane without
    // a drafter.
    pub(crate) fn of(cfg: &EngineConfig, fp8: bool) -> Result<Option<Self>, String> {
        if !cfg.fp8_calibrate {
            return Ok(None);
        }
        if fp8 || !matches!(cfg.kv_dtype, KvDtype::KvBf16) || cfg.lanes > 1 || cfg.spec.is_some() {
            return Err("an FP8 calibration pass runs BF16 weights and K/V on one lane without speculation".into());
        }
        if cfg.q4_save_prefill.is_some() {
            return Err("--q4-save-prefill is not supported during FP8 calibration".into());
        }
        if cfg.q4_resume_prefill.is_some() {
            return Err("--q4-resume-prefill is not supported during FP8 calibration".into());
        }
        Ok(Some(Self(Arc::new(Mutex::new(ActCalibrator::new())))))
    }

    /// The engine can keep a layer's feed-forward block in BF16 ([`ActCalibrator::kept`]).
    pub(crate) fn keeping_mlp(self) -> Self {
        let measured = std::mem::take(&mut *self.lock()).keeping_mlp();
        *self.lock() = measured;
        self
    }

    fn lock(&self) -> MutexGuard<'_, ActCalibrator> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// What was measured so far.
    pub(crate) fn measured(&self) -> ActCalibrator {
        self.lock().clone()
    }

    /// Folds the first `rows` rows of `sites` into the statistics. Every program that wrote them
    /// has drained.
    // TODO(rusty-bends-overhaul): every site lies inside `slab` and holds at least `rows` rows.
    pub(crate) fn fold<'a>(
        &self,
        s: &mut DagSession,
        slab: ResidentBuffer,
        sites: impl IntoIterator<Item = &'a Site>,
        rows: usize,
    ) -> Result<(), String> {
        for site in sites {
            let bytes = site.width * rows as u64 * 2;
            if rows == 0 || bytes > site.span.bytes() || !slab.span().contains(site.span) {
                return Err(format!("calibration site {} has no {rows} rows of {} features", site.name, site.width));
            }
            let at = site.span.address() - slab.span().address();
            let data = s.download_range(slab, at, bytes).map_err(|e| format!("calibration read of site {}: {e}", site.name))?;
            self.lock().observe_bytes(&site.name, &data);
        }
        Ok(())
    }

    /// Reads `prompt` in tiles of up to `tile` tokens, `pass(tokens, position)` each, and generates
    /// nothing.
    // TODO(rusty-bends-overhaul): every token is in one tile, and a pass that left a value that is
    // not finite ends the calibration.
    pub(crate) fn run(
        &self,
        prompt: &[u32],
        tile: usize,
        stop: &AtomicBool,
        mut pass: impl FnMut(&[u32], usize) -> Result<(), String>,
    ) -> Result<GenReport, String> {
        let start = Instant::now();
        let mut pos = 0;
        for tokens in prompt.chunks(tile) {
            if stop.load(Ordering::Relaxed) {
                break;
            }
            pass(tokens, pos).map_err(|e| format!("FP8 calibration at {pos}: {e}"))?;
            pos += tokens.len();
            let mut seen = self.lock();
            if let Some(site) = seen.non_finite_site() {
                return Err(format!("the BF16 pass left a NaN or infinite activation at site {site}"));
            }
            seen.add_rows(tokens.len() as u64);
        }
        Ok(GenReport {
            prompt_tokens: prompt.len(),
            ttft_ms: start.elapsed().as_secs_f64() * 1e3,
            stopped_by_cancel: pos < prompt.len(),
            ..GenReport::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_calibration_reads_every_token_once_and_stops_on_a_bad_value() {
        let cal = Calibration(Arc::new(Mutex::new(ActCalibrator::new())));
        let prompt: Vec<u32> = (0..300).collect();
        let (stop, mut seen) = (AtomicBool::new(false), vec![]);
        let r = cal.run(&prompt, 128, &stop, |t, at| {
            assert_eq!(at, seen.len());
            seen.extend_from_slice(t);
            Ok(())
        });
        let r = r.unwrap();
        assert_eq!((seen, r.prompt_tokens, r.stopped_by_cancel), (prompt.clone(), 300, false));
        assert_eq!(cal.measured().rows_seen(), 300);
        let mut passes = 0;
        let r = cal.run(&prompt, 128, &stop, |_, _| {
            passes += 1;
            stop.store(true, Ordering::Relaxed);
            Ok(())
        });
        assert!(r.unwrap().stopped_by_cancel && passes == 1);
        stop.store(false, Ordering::Relaxed);
        let bad = cal.run(&prompt, 128, &stop, |_, _| {
            cal.lock().observe_bytes("L3_h", &0x7fc0u16.to_le_bytes());
            Ok(())
        });
        assert!(bad.unwrap_err().contains("L3_h"));
    }

    #[test]
    fn a_calibration_load_is_bf16_on_one_lane_without_a_drafter() {
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        assert!(Calibration::of(&cfg, false).unwrap().is_none());
        cfg.fp8_calibrate = true;
        assert!(Calibration::of(&cfg, false).unwrap().is_some());
        assert!(Calibration::of(&cfg, true).unwrap_err().contains("calibration"));
        cfg.lanes = 2;
        assert!(Calibration::of(&cfg, false).unwrap_err().contains("one lane"));
        cfg.lanes = 1;
        cfg.q4_save_prefill = Some("save".into());
        assert!(Calibration::of(&cfg, false).unwrap_err().contains("--q4-save-prefill"));
        cfg.q4_save_prefill = None;
        cfg.q4_resume_prefill = Some("resume".into());
        assert!(Calibration::of(&cfg, false).unwrap_err().contains("--q4-resume-prefill"));
    }
}

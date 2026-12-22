//! What the card tests of the encoders share: a session, and the comparison with host rows.
use super::DirectVit;
use crate::engine::direct_owner;
use crate::fp8::bf16_to_f32;
use crate::live_report::LiveReporter;
use g2cf_exec::{
    runtime::dag::DagSession,
    tpc::{Coefficients, H6_VERSION},
};
use std::path::{Path, PathBuf};

/// A path from the environment.
pub(crate) fn path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name}")))
}

/// Run `check` in a session with room for the towers. Needs the card and `GAUDIUM_H6`.
pub(crate) fn on_card(model: &Path, towers: &[super::Tower], check: impl FnOnce(&mut DagSession, &LiveReporter)) {
    let bytes = towers.iter().map(|t| DirectVit::hbm_bytes(t).unwrap()).sum();
    let _grant = direct_owner::acquire(None).unwrap();
    let live = LiveReporter::for_active_device(model);
    live.set_phase("loading", "vision encoder test");
    let h6 = std::fs::read(path("GAUDIUM_H6")).unwrap();
    let mut session = DagSession::open_stock_sram(direct_owner::stock_config(bytes).unwrap()).unwrap();
    session.install_h6(&Coefficients::verify(H6_VERSION, &h6).unwrap()).unwrap();
    check(&mut session, &live);
    session.close().unwrap();
}

/// The mean and the lowest cosine between the BF16 rows of `got` and `want`.
pub(crate) fn cosines(got: &[u16], want: &[u16], width: usize) -> [f64; 2] {
    assert_eq!(got.len(), want.len());
    let mut all = Vec::new();
    for (a, b) in got.chunks_exact(width).zip(want.chunks_exact(width)) {
        let mut s = [0f64; 3];
        for (&a, &b) in a.iter().zip(b) {
            let (a, b) = (f64::from(bf16_to_f32(a)), f64::from(bf16_to_f32(b)));
            s = [s[0] + a * b, s[1] + a * a, s[2] + b * b];
        }
        all.push(s[0] / (s[1] * s[2]).sqrt());
    }
    assert!(!all.is_empty() && all.iter().all(|c| c.is_finite()));
    [all.iter().sum::<f64>() / all.len() as f64, all.iter().copied().fold(1.0, f64::min)]
}

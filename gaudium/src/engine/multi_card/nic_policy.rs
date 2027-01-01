//! Pre-open NIC-core and network-eDMA exclusivity policy for multi-card models (Rule 8).
//!
//! Host memory uses PDMA and leaves the scale-up image available to tools.
//! With network transport, NIC cores and network eDMAs belong to inter-card exchanges
//! (the exchange cluster image and Gaudium's single-card NIC-core tools replace the same scale-up
//! cluster image; one process can load only one).
//!
//! - **`world_size <= 1`**: Every NIC-core feature works unchanged.
//! - **Network transport and `world_size >= 2`**:
//!   - A NIC-core or network-eDMA feature asked for explicitly for this model (single-model process
//!     or per-model flag) is **refused before any card is opened**, naming the feature and reason.
//!   - A NIC-core feature enabled only via a server-wide default (in a multi-model server) is
//!     disabled for this model and recorded in [`NicPolicyDecision::options_off`]
//!     (`Vec<crate::nic::options::Unavailable>`) for logs, `/props`, and the Web UI — never silent.
//!   - Host/TPC-only counterparts (TPC-only steering without ARC 48
//!     readout, and prefix parking) remain allowed.

use super::transport::TransportKind;
use crate::nic::options::Unavailable;

/// Every feature that occupies a NIC ARC core or a reserved network eDMA engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NicCoreFeature {
    /// `--mind-reader` (reads hidden rows via NIC readout core).
    MindReader,
    /// `--context-radar` when backed by a NIC readout core.
    ContextRadarNic,
    /// `--observatory` (ARC 49).
    Observatory,
    /// `--steer` when using ARC 48 NIC readout/control (TPC-only steering stays allowed).
    SteeringNic,
    /// `--direct-nic` / `--q4-direct-nic` staged NIC tap profile.
    DirectNic,
}

impl NicCoreFeature {
    pub const ALL: [Self; 5] = [
        Self::MindReader,
        Self::ContextRadarNic,
        Self::Observatory,
        Self::SteeringNic,
        Self::DirectNic,
    ];

    /// Canonical CLI flag shown in error messages, logs, `/props`, and the UI.
    pub const fn flag(self) -> &'static str {
        match self {
            Self::MindReader => "--mind-reader",
            Self::ContextRadarNic => "--context-radar",
            Self::Observatory => "--observatory",
            Self::SteeringNic => "--steer",
            Self::DirectNic => "--direct-nic",
        }
    }

    /// Hardware resource reserved by inter-card exchanges on `world_size >= 2`.
    pub const fn hardware_conflict(self) -> &'static str {
        match self {
            Self::MindReader => "NIC readout core",
            Self::ContextRadarNic => "NIC context-radar core",
            Self::Observatory => "NIC observatory core (ARC 49)",
            Self::SteeringNic => "NIC steering core (ARC 48)",
            Self::DirectNic => "Direct NIC tap firmware image",
        }
    }
}

/// How a feature was requested for a model load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FeatureAsk {
    /// Not enabled.
    #[default]
    Off,
    /// Enabled by a server-wide default in a multi-model server (may be disabled per multi-card
    /// model and surfaced via `options_off` in logs, `/props`, and Web UI).
    ServerDefault,
    /// Explicitly requested for this model (single-model process or per-model override): MUST be
    /// refused before opening any card when `world_size >= 2`.
    ExplicitForModel,
}

/// Complete pre-open feature ask for one model load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NicCoreFeatureRequest {
    pub mind_reader: FeatureAsk,
    pub context_radar_nic: FeatureAsk,
    pub observatory: FeatureAsk,
    pub steering_nic: FeatureAsk,
    pub direct_nic: FeatureAsk,
    // Non-NIC counterparts tracked explicitly so callers and tests verify they remain allowed:
    pub steering_tpc_only: bool,
    pub prefix_park_d2d: bool,
}

impl NicCoreFeatureRequest {
    /// Returns the [`FeatureAsk`] for a specific [`NicCoreFeature`].
    pub const fn ask_for(&self, feature: NicCoreFeature) -> FeatureAsk {
        match feature {
            NicCoreFeature::MindReader => self.mind_reader,
            NicCoreFeature::ContextRadarNic => self.context_radar_nic,
            NicCoreFeature::Observatory => self.observatory,
            NicCoreFeature::SteeringNic => self.steering_nic,
            NicCoreFeature::DirectNic => self.direct_nic,
        }
    }

    /// Sets the [`FeatureAsk`] for one [`NicCoreFeature`].
    pub fn with_feature(mut self, feature: NicCoreFeature, ask: FeatureAsk) -> Self {
        match feature {
            NicCoreFeature::MindReader => self.mind_reader = ask,
            NicCoreFeature::ContextRadarNic => self.context_radar_nic = ask,
            NicCoreFeature::Observatory => self.observatory = ask,
            NicCoreFeature::SteeringNic => self.steering_nic = ask,
            NicCoreFeature::DirectNic => self.direct_nic = ask,
        }
        self
    }

    /// Builds a request directly from the process-wide NIC/Direct options for a single-model or
    /// multi-model server load (caller supplies whether each flag was explicitly asked for this
    /// specific model vs inherited from server-wide defaults).
    pub fn from_process_flags(
        several_models: bool,
        mind_reader: bool,
        context_radar_nic: bool,
        observatory: bool,
        steering_nic: bool,
        direct_nic: bool,
    ) -> Self {
        let ask = |on: bool| {
            if !on {
                FeatureAsk::Off
            } else if several_models {
                FeatureAsk::ServerDefault
            } else {
                FeatureAsk::ExplicitForModel
            }
        };
        Self {
            mind_reader: ask(mind_reader),
            context_radar_nic: ask(context_radar_nic),
            observatory: ask(observatory),
            steering_nic: ask(steering_nic),
            direct_nic: ask(direct_nic),
            ..Self::default()
        }
    }
}

/// Outcome of the pre-open Rule 8 check.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NicPolicyDecision {
    /// Server-wide default features disabled for this multi-card model (surfaced in logs, `/props`,
    /// and the Web UI so no feature is ever silently dropped).
    pub options_off: Vec<Unavailable>,
    /// True if NIC-core features remain permitted (`world_size <= 1`).
    pub nic_cores_available_for_tools: bool,
}

/// Single shared pre-open check enforcing Rule 8 BEFORE any card is opened.
///
/// - For a single card or host-memory hops: every feature is permitted unchanged (`options_off` is empty).
/// - For multiple cards with a network transport:
///   - Any [`FeatureAsk::ExplicitForModel`] feature returns `Err` naming the feature and reason.
///   - Any [`FeatureAsk::ServerDefault`] feature is disabled and listed in `options_off`.
///   - Non-NIC counterparts (`steering_tpc_only`,
///     `prefix_park_d2d`) are unaffected.
// TODO(proof #1217): on network hops, no NIC-core or network-eDMA feature is
// silently enabled or silently dropped; explicit asks fail closed before any card open, and
// server-wide defaults produce an explicit `Unavailable` entry for logs and `/props`.
// TODO(proof #1217): only a validated host-memory hop leaves the NIC image free on multiple cards.
pub fn check_nic_core_features(
    world_size: usize,
    transport: TransportKind,
    model_label: &str,
    req: &NicCoreFeatureRequest,
) -> Result<NicPolicyDecision, String> {
    if world_size == 0 {
        return Err(format!("{model_label}: world_size must be >= 1"));
    }
    if world_size == 1 || transport == TransportKind::HostMemory {
        return Ok(NicPolicyDecision {
            options_off: Vec::new(),
            nic_cores_available_for_tools: true,
        });
    }

    let mut explicit_refusals = Vec::new();
    let mut options_off = Vec::new();

    for feature in NicCoreFeature::ALL {
        let why = format!(
            "{} uses the {} which is reserved for inter-card exchanges on {world_size}-card models",
            feature.flag(),
            feature.hardware_conflict(),
        );
        match req.ask_for(feature) {
            FeatureAsk::Off => {}
            FeatureAsk::ExplicitForModel => {
                explicit_refusals.push(why);
            }
            FeatureAsk::ServerDefault => {
                options_off.push(Unavailable {
                    flag: feature.flag(),
                    why,
                });
            }
        }
    }

    if !explicit_refusals.is_empty() {
        return Err(format!(
            "refusing to open {world_size}-card model '{model_label}': {}",
            explicit_refusals.join("; ")
        ));
    }

    Ok(NicPolicyDecision {
        options_off,
        nic_cores_available_for_tools: false,
    })
}

/// Inspects the process's configured NIC/Direct/prefix-park options (`nic::options::get()`,
/// `nic::options::several_models()`, `prefix_park::config_for`) and runs the Rule 8 pre-open
/// check for `model_id` on `world_size` cards.
///
/// Any server-wide default disabled by Rule 8 is also recorded via `nic::options::note_off` so
/// `/props`, start logs, and the Web UI report every disabled option explicitly (never silently).
pub fn check_and_note_process_nic_policy(
    world_size: usize,
    transport: TransportKind,
    model_id: &str,
    direct_nic_configured: bool,
) -> Result<NicPolicyDecision, String> {
    let opts = crate::nic::options::get();
    let several = crate::nic::options::several_models();
    let ask_global = |on: bool| {
        if !on {
            FeatureAsk::Off
        } else if several {
            FeatureAsk::ServerDefault
        } else {
            FeatureAsk::ExplicitForModel
        }
    };
    let mind_reader = mind_reader_ask(opts, crate::nic::options::configured(), model_id, several);
    let steer_explicit = opts.steer_by_model.iter().any(|(m, _)| m == model_id);
    let steering_nic = if steer_explicit {
        FeatureAsk::ExplicitForModel
    } else {
        ask_global(opts.steer_file.is_some())
    };

    let req = NicCoreFeatureRequest {
        mind_reader,
        context_radar_nic: ask_global(opts.radar),
        observatory: ask_global(opts.observatory),
        steering_nic,
        direct_nic: ask_global(direct_nic_configured),
        ..NicCoreFeatureRequest::default()
    };
    let decision = check_nic_core_features(world_size, transport, model_id, &req)?;
    for u in &decision.options_off {
        crate::nic::options::note_off(u.flag, u.why.clone());
    }
    Ok(decision)
}

fn mind_reader_ask(
    active: &crate::nic::options::Options,
    configured: &crate::nic::options::Options,
    model_id: &str,
    several: bool,
) -> FeatureAsk {
    if active.probes_for(Some(model_id)).is_none() {
        FeatureAsk::Off
    } else if configured
        .probes_by_model
        .iter()
        .any(|(m, p)| m == model_id && !crate::nic::options::probes_off(p))
    {
        FeatureAsk::ExplicitForModel
    } else if several {
        FeatureAsk::ServerDefault
    } else {
        FeatureAsk::ExplicitForModel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_host_hops_leave_the_network_image_unclaimed() {
        let mut req = NicCoreFeatureRequest::default();
        for f in NicCoreFeature::ALL {
            req = req.with_feature(f, FeatureAsk::ExplicitForModel);
        }
        for cards in [2, 4, 8] {
            let host = check_nic_core_features(cards, TransportKind::HostMemory, "host", &req).unwrap();
            assert!(host.nic_cores_available_for_tools && host.options_off.is_empty());
            for kind in [TransportKind::NicRawDb, TransportKind::NicWtd, TransportKind::VendorNicFw, TransportKind::SingleCard] {
                assert!(check_nic_core_features(cards, kind, "network", &req).is_err());
            }
        }
        assert!(check_nic_core_features(0, TransportKind::HostMemory, "empty", &req).is_err());
    }

    #[test]
    fn single_card_keeps_every_nic_core_feature_unchanged() {
        let mut all_explicit = NicCoreFeatureRequest {
            steering_tpc_only: true,
            prefix_park_d2d: true,
            ..NicCoreFeatureRequest::default()
        };
        for f in NicCoreFeature::ALL {
            all_explicit = all_explicit.with_feature(f, FeatureAsk::ExplicitForModel);
        }
        let dec = check_nic_core_features(1, TransportKind::SingleCard, "single-card-model", &all_explicit).unwrap();
        assert!(dec.nic_cores_available_for_tools);
        assert!(dec.options_off.is_empty());
    }

    #[test]
    fn two_and_four_cards_refuse_every_explicit_nic_core_and_net_edma_feature_pre_open() {
        for world_size in [2usize, 4, 8] {
            for f in NicCoreFeature::ALL {
                let req = NicCoreFeatureRequest::default()
                    .with_feature(f, FeatureAsk::ExplicitForModel);
                let err = check_nic_core_features(world_size, TransportKind::NicWtd, "multi-model", &req).unwrap_err();
                assert!(err.contains(f.flag()), "world={world_size} {f:?}: {err}");
                assert!(
                    err.contains("inter-card exchanges"),
                    "world={world_size} {f:?}: {err}"
                );
            }
        }
    }

    #[test]
    fn multi_model_server_defaults_disable_nic_core_features_explicitly_in_options_off() {
        for f in NicCoreFeature::ALL {
            let req = NicCoreFeatureRequest::default().with_feature(f, FeatureAsk::ServerDefault);
            let dec = check_nic_core_features(2, TransportKind::NicRawDb, "multi-model", &req).unwrap();
            assert!(!dec.nic_cores_available_for_tools);
            assert_eq!(dec.options_off.len(), 1);
            assert_eq!(dec.options_off[0].flag, f.flag());
            assert!(dec.options_off[0].why.contains("inter-card exchanges"));
        }
    }

    #[test]
    fn non_nic_counterparts_remain_allowed_on_multi_card_models() {
        let req = NicCoreFeatureRequest {
            steering_tpc_only: true,
            prefix_park_d2d: true,
            ..NicCoreFeatureRequest::default()
        };
        for world_size in [2usize, 4, 8] {
            let dec = check_nic_core_features(world_size, TransportKind::NicWtd, "multi-model", &req).unwrap();
            assert!(!dec.nic_cores_available_for_tools);
            assert!(dec.options_off.is_empty());
        }
    }

    #[test]
    fn per_model_mind_reader_off_and_on_map_to_expected_rule8_feature_asks() {
        use crate::nic::options::{for_disabled, Options, PROBES_AUTO, PROBES_OFF, PROBES_ON};
        let cfg = Options {
            probes_file: Some(PROBES_AUTO.into()),
            probes_by_model: vec![
                ("flash".into(), PROBES_OFF.into()),
                ("pinned".into(), PROBES_ON.into()),
            ],
            ..Options::default()
        };
        assert_eq!(mind_reader_ask(&cfg, &cfg, "flash", true), FeatureAsk::Off);
        assert_eq!(mind_reader_ask(&cfg, &cfg, "flash", false), FeatureAsk::Off);
        assert_eq!(mind_reader_ask(&cfg, &cfg, "nano", true), FeatureAsk::ServerDefault);
        assert_eq!(mind_reader_ask(&cfg, &cfg, "nano", false), FeatureAsk::ExplicitForModel);
        assert_eq!(mind_reader_ask(&cfg, &cfg, "pinned", true), FeatureAsk::ExplicitForModel);

        let global_off = Options {
            probes_file: Some(PROBES_OFF.into()),
            ..Options::default()
        };
        assert_eq!(mind_reader_ask(&global_off, &global_off, "flash", false), FeatureAsk::Off);
        assert_eq!(mind_reader_ask(for_disabled(4), &cfg, "pinned", true), FeatureAsk::Off);
    }
}

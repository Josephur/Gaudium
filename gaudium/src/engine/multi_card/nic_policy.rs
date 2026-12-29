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
//!   - Host/TPC-only counterparts (host `--flight-recorder`, TPC-only steering without ARC 48
//!     readout, and `--prefix-park-copy d2d`) remain allowed. The command line refuses
//!     `--circuit-breaker` itself on any model.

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
    /// `--circuit-breaker-nic` (ARC 68).
    CircuitBreakerNic,
    /// `--flight-recorder-nic` (ARC 47; plain host `--flight-recorder` stays allowed).
    FlightRecorderNic,
    /// `--steer` when using ARC 48 NIC readout/control (TPC-only steering stays allowed).
    SteeringNic,
    /// `--nic-firmware <image>`.
    NicFirmware,
    /// `--nic-selftest`.
    NicSelftest,
    /// `--direct-nic` / `--q4-direct-nic` staged NIC tap profile.
    DirectNic,
    /// `--prefix-park-copy edma` (`synapse/net_edma.rs`, network eDMAs reserved on `>= 2` cards).
    PrefixParkEdma,
}

impl NicCoreFeature {
    pub const ALL: [Self; 10] = [
        Self::MindReader,
        Self::ContextRadarNic,
        Self::Observatory,
        Self::CircuitBreakerNic,
        Self::FlightRecorderNic,
        Self::SteeringNic,
        Self::NicFirmware,
        Self::NicSelftest,
        Self::DirectNic,
        Self::PrefixParkEdma,
    ];

    /// Canonical CLI flag shown in error messages, logs, `/props`, and the UI.
    pub const fn flag(self) -> &'static str {
        match self {
            Self::MindReader => "--mind-reader",
            Self::ContextRadarNic => "--context-radar",
            Self::Observatory => "--observatory",
            Self::CircuitBreakerNic => "--circuit-breaker-nic",
            Self::FlightRecorderNic => "--flight-recorder-nic",
            Self::SteeringNic => "--steer",
            Self::NicFirmware => "--nic-firmware",
            Self::NicSelftest => "--nic-selftest",
            Self::DirectNic => "--direct-nic",
            Self::PrefixParkEdma => "--prefix-park-copy edma",
        }
    }

    /// Hardware resource reserved by inter-card exchanges on `world_size >= 2`.
    pub const fn hardware_conflict(self) -> &'static str {
        match self {
            Self::MindReader => "NIC readout core",
            Self::ContextRadarNic => "NIC context-radar core",
            Self::Observatory => "NIC observatory core (ARC 49)",
            Self::CircuitBreakerNic => "NIC circuit-breaker core (ARC 68)",
            Self::FlightRecorderNic => "NIC flight-recorder core (ARC 47)",
            Self::SteeringNic => "NIC steering core (ARC 48)",
            Self::NicFirmware => "scale-up NIC firmware image",
            Self::NicSelftest => "scale-up NIC firmware image",
            Self::DirectNic => "Direct NIC tap firmware image",
            Self::PrefixParkEdma => "network eDMA engines",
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
    pub circuit_breaker_nic: FeatureAsk,
    pub flight_recorder_nic: FeatureAsk,
    pub steering_nic: FeatureAsk,
    pub nic_firmware: FeatureAsk,
    pub nic_selftest: FeatureAsk,
    pub direct_nic: FeatureAsk,
    pub prefix_park_edma: FeatureAsk,
    // Non-NIC counterparts tracked explicitly so callers and tests verify they remain allowed:
    pub circuit_breaker_host: bool,
    pub flight_recorder_host: bool,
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
            NicCoreFeature::CircuitBreakerNic => self.circuit_breaker_nic,
            NicCoreFeature::FlightRecorderNic => self.flight_recorder_nic,
            NicCoreFeature::SteeringNic => self.steering_nic,
            NicCoreFeature::NicFirmware => self.nic_firmware,
            NicCoreFeature::NicSelftest => self.nic_selftest,
            NicCoreFeature::DirectNic => self.direct_nic,
            NicCoreFeature::PrefixParkEdma => self.prefix_park_edma,
        }
    }

    /// Sets the [`FeatureAsk`] for one [`NicCoreFeature`].
    pub fn with_feature(mut self, feature: NicCoreFeature, ask: FeatureAsk) -> Self {
        match feature {
            NicCoreFeature::MindReader => self.mind_reader = ask,
            NicCoreFeature::ContextRadarNic => self.context_radar_nic = ask,
            NicCoreFeature::Observatory => self.observatory = ask,
            NicCoreFeature::CircuitBreakerNic => self.circuit_breaker_nic = ask,
            NicCoreFeature::FlightRecorderNic => self.flight_recorder_nic = ask,
            NicCoreFeature::SteeringNic => self.steering_nic = ask,
            NicCoreFeature::NicFirmware => self.nic_firmware = ask,
            NicCoreFeature::NicSelftest => self.nic_selftest = ask,
            NicCoreFeature::DirectNic => self.direct_nic = ask,
            NicCoreFeature::PrefixParkEdma => self.prefix_park_edma = ask,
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
        circuit_breaker_nic: bool,
        flight_recorder_nic: bool,
        steering_nic: bool,
        nic_firmware: bool,
        nic_selftest: bool,
        direct_nic: bool,
        prefix_park_edma: bool,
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
            circuit_breaker_nic: ask(circuit_breaker_nic),
            flight_recorder_nic: ask(flight_recorder_nic),
            steering_nic: ask(steering_nic),
            nic_firmware: ask(nic_firmware),
            nic_selftest: ask(nic_selftest),
            direct_nic: ask(direct_nic),
            prefix_park_edma: ask(prefix_park_edma),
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
///   - Non-NIC counterparts (`circuit_breaker_host`, `flight_recorder_host`, `steering_tpc_only`,
///     `prefix_park_d2d`) are unaffected.
// TODO(rusty-bends-overhaul): on network hops, no NIC-core or network-eDMA feature is
// silently enabled or silently dropped; explicit asks fail closed before any card open, and
// server-wide defaults produce an explicit `Unavailable` entry for logs and `/props`.
// TODO(rusty-bends-overhaul): only a validated host-memory hop leaves the NIC image free on multiple cards.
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
    nic_firmware_configured: bool,
    nic_selftest: bool,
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
    let probes_explicit = opts.probes_by_model.iter().any(|(m, _)| m == model_id);
    let mind_reader = if probes_explicit {
        FeatureAsk::ExplicitForModel
    } else {
        ask_global(opts.probes_file.is_some())
    };
    let steer_explicit = opts.steer_by_model.iter().any(|(m, _)| m == model_id);
    let steering_nic = if steer_explicit {
        FeatureAsk::ExplicitForModel
    } else {
        ask_global(opts.steer_file.is_some())
    };
    let park_edma = crate::prefix_park::config_for(Some(model_id))
        .is_some_and(|c| c.copy == crate::prefix_park::CopyPath::Edma);

    let req = NicCoreFeatureRequest {
        mind_reader,
        context_radar_nic: ask_global(opts.radar),
        observatory: ask_global(opts.observatory),
        circuit_breaker_nic: ask_global(opts.watchdog),
        flight_recorder_nic: ask_global(opts.recorder),
        steering_nic,
        nic_firmware: ask_global(nic_firmware_configured),
        nic_selftest: ask_global(nic_selftest),
        direct_nic: ask_global(direct_nic_configured),
        prefix_park_edma: ask_global(park_edma),
        ..NicCoreFeatureRequest::default()
    };
    let decision = check_nic_core_features(world_size, transport, model_id, &req)?;
    for u in &decision.options_off {
        crate::nic::options::note_off(u.flag, u.why.clone());
    }
    Ok(decision)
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
            circuit_breaker_host: true,
            flight_recorder_host: true,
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
            circuit_breaker_host: true,
            flight_recorder_host: true,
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
}

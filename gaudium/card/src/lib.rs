//! Gaudium card-access crate: Synapse runtime, MME/NIC firmware sidecars, live telemetry.
#![allow(dead_code)]

pub use gaudium_base::{
    base64, card_meter, core, digest, fp8, fp8_names, graph, heap_meter,
    host_clock, hostmem, hw_block, json, logit_row, prefix_park, safetensors, sha256, signals, tls,
    tls_cert, decisions, verified, wide,
};

pub mod live_profile;
pub mod live_report;
pub mod mme;
pub mod nic;
pub mod synapse;

//! Card access beside the G2CFirm SDK: the NIC cores, live telemetry, and the checks before a card is opened.
#![allow(dead_code)]

pub use gaudium_base::{
    base64, card_meter, core, digest, fp8, fp8_names, graph, heap_meter,
    host_clock, hostmem, hw_block, json, logit_row, prefix_park, safetensors, sha256, signals, tls,
    tls_cert, decisions, verified, wide,
};

pub mod live_profile;
pub mod live_report;
pub mod nic;
pub mod preflight;
pub mod profiler;
pub mod scal_fw;
pub mod upload;
pub mod xfer;

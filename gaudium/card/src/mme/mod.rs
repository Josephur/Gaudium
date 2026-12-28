//! Gaudi 2 MME Engine ARC sidecar firmware (`--mme-firmware <image>`, ABI `G2CF_MME_INDIRECT_V1`).
//!
//! Mirrors `crate::nic`: before `libSynapse.so` loads, [`start`] validates the supplied engine
//! container, stages it beside stock images in a private directory, and appends RFC 6902 patch
//! operations for `/gaudi2/cores/engine_clusters/1` (`mme`) to `SCAL_CFG_OVERRIDE_PATH`. Once the
//! device is opened, [`cores`] maps both MME Engine ARC DCCMs (`ARC31` / `DCORE0_MME_0` and
//! `ARC32` / `DCORE2_MME_0`), verifies the `G2M1` control block, provides verified indirect-mode
//! configuration, and always restores `MODE_PASSTHROUGH` during device teardown after stream drain.

pub mod cores;
pub mod fp8_names;
pub mod layout;
pub mod recipe_map;
pub mod selftest;
pub mod start;

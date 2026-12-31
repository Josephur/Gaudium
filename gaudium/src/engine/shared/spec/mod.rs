//! Speculative decoding as every family configures and counts it. The graphs and the decode loops stay with the
//! families; these are the types and the host rules they pass between each other.

pub mod budget;
pub mod info;
pub mod length;
pub mod lookup;
pub mod method;
pub mod share;
pub mod stats;
pub mod trials;
pub mod width;

pub use budget::{DraftBudget, StepCost, StepTook};
pub use info::{DirectDrafting, SpecInfo};
pub use length::DraftTokens;
pub use method::{OracleRequest, SpecConfig, SpecMethod, SPEC_MAX_ROWS};
pub use share::{LaneShare, SharedWidth};
pub use stats::SpecStats;
pub use trials::{Quote, StepClock, Trials};
pub use width::WidthPolicy;

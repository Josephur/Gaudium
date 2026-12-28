//! Re-exports of `gaudium_card::nic`, plus engine-coupled steering and insight options.

pub use gaudium_card::nic::*;
pub mod steer;

pub mod options {
    pub use gaudium_card::nic::options::*;

/// For an engine family whose tap description is still pending (`engine::insight::PENDING`): a
/// feature asked for is off for its models on a server of
/// several models (and says so), and fails the load otherwise (`decide`); the capture, a tool,
/// always fails it.
pub fn untapped_engine(family: crate::model_spec::ModelFamily) -> Result<(), String> {
    let Some((engine, issue)) = crate::engine::insight::pending(family) else {
        return Ok(());
    };
    untapped_reason(engine, &format!("its step taps are not described (#{issue})"))
}
}

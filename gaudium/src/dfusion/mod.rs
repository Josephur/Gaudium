//! DFusion adapts proposals from verified output. The target remains frozen.
mod adapter;
mod checkpoint;
mod config;
mod curriculum;
mod evaluation;
mod model;
mod power;
mod runtime;
pub(crate) mod stream;
pub(crate) use runtime::Foreground;
pub use runtime::{admit, check_seed, Runtime};
pub use stream::Tap;

pub use checkpoint::{export, inspect};
pub use config::{Arguments, Modes, Options};
pub use model::Backend;

/// Keep an unconfigured engine on its normal generation path.
pub fn generate(
    runtime: Option<&Runtime>,
    engine: &mut dyn crate::engine::GenEngine,
    ids: &[i32],
    params: &crate::engine::GenParams,
    label: Option<&str>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    emit: &mut dyn FnMut(i32),
) -> Result<crate::engine::GenReport, String> {
    match runtime {
        Some(r) => r.generate(engine, ids, params, label, cancel, emit),
        None => engine.generate_cancellable(ids, params, cancel, emit),
    }
}

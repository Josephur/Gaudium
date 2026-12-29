//! DFusion adapts proposals from verified output. The target remains frozen.
mod adapter;
mod checkpoint;
mod config;
mod curriculum;
mod direct;
mod evaluation;
mod model;
pub(crate) mod power;
mod runtime;
pub(crate) mod stream;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use runtime::BatchTeacher;
pub(crate) use runtime::Foreground;
pub use runtime::{admit, check_seed, Runtime};
pub(crate) use runtime::{Fit, Saved};
pub(crate) use checkpoint::Needs;
pub(crate) use config::Origin;
pub use stream::Tap;

pub use checkpoint::{export, inspect};

/// The bounded identity of a target checkpoint directory (its configuration, tokenizer and
/// weight shards), as a learning file binds it: for other files that belong to one checkpoint.
/// `target`: with its tokenizer (a drafter has none).
pub(crate) fn checkpoint_fingerprint(
    dir: &std::path::Path,
    h: &mut crate::synapse::recipe_cache::Sha256,
    target: bool,
) -> std::io::Result<()> {
    checkpoint::fingerprint(dir, h, target)
}

/// The files in a target's folder that say how its text becomes tokens.
pub(crate) fn tokenizer_files(dir: &std::path::Path) -> std::io::Result<Vec<String>> {
    checkpoint::tokenizer_files(dir)
}
pub use config::{Arguments, Modes, Options};
pub use model::Backend;

/// Information shared by admission, label collection and generation.
/// Media prompts may contain placeholders and never produce prompt labels.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub category: Option<&'a str>,
    pub media: bool,
    // HTTP admits before tokenization or queueing. Direct callers enter
    // generation immediately and use the current controls.
    pub(crate) admission: Option<u64>,
    pub(crate) training: bool,
    /// Set once the client or a stop of the server ends the reply early.
    pub(crate) cut: Option<&'a std::sync::atomic::AtomicBool>,
}

impl<'a> Request<'a> {
    pub fn text(category: Option<&'a str>) -> Self {
        Self::new(category, false)
    }

    pub fn new(category: Option<&'a str>, media: bool) -> Self {
        Self {
            category,
            media,
            admission: None,
            training: true,
            cut: None,
        }
    }

    pub(crate) fn cut_by(mut self, flag: &'a std::sync::atomic::AtomicBool) -> Self {
        self.cut = Some(flag);
        self
    }

    /// Whether `report` is of a reply that was cut, and so no example. The engine reports the same for one
    /// that is complete: at a stop string, the call limit or the repetition guard the server ends it.
    /// Without a flag nobody but the user ends a reply early.
    fn cuts(self, report: &crate::engine::GenReport) -> bool {
        report.stopped_by_cancel && self.cut.is_none_or(|f| f.load(std::sync::atomic::Ordering::Relaxed))
    }

    // TODO(rusty-bends-overhaul): a request allowed past EOS cannot
    // supply labels, observations or replays to either generation path.
    pub(crate) fn for_turn(mut self, stop_on_eos: bool) -> Self {
        self.training &= stop_on_eos;
        self
    }

    // TODO(rusty-bends-overhaul): a later control change may revoke an
    // admission but can never enroll an older request in a new session.
    fn current(self, version: u64) -> bool {
        self.training && self.admission.is_none_or(|v| v == version)
    }
}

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
    generate_request(
        runtime,
        engine,
        ids,
        params,
        Request::text(label),
        cancel,
        emit,
    )
}

/// Media requests can contribute verified replies only. Their prompts
/// can contain placeholders and never become text training examples.
pub fn generate_request(
    runtime: Option<&Runtime>,
    engine: &mut dyn crate::engine::GenEngine,
    ids: &[i32],
    params: &crate::engine::GenParams,
    request: Request<'_>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    emit: &mut dyn FnMut(i32),
) -> Result<crate::engine::GenReport, String> {
    use crate::engine::GenerationCancel;
    generate_request_with_cancel(runtime, engine, ids, params, request, GenerationCancel::Borrowed(cancel), emit)
}

pub(crate) fn generate_request_with_cancel(
    runtime: Option<&Runtime>,
    engine: &mut dyn crate::engine::GenEngine,
    ids: &[i32],
    params: &crate::engine::GenParams,
    request: Request<'_>,
    cancel: crate::engine::GenerationCancel<'_>,
    emit: &mut dyn FnMut(i32),
) -> Result<crate::engine::GenReport, String> {
    match runtime {
        Some(r) => r.generate_request(engine, ids, params, request, cancel, emit),
        None => engine.generate_with_cancel(ids, params, cancel, emit),
    }
}

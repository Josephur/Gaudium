//! Gemma 4 with several lanes: what is allowed, the K/V source of a layer, and the size of the sliding ring.
//!
//! - KV-sharing resolution & binding (`g4l_kv_source`, `g4l_kv_source_valid`): unshared layers
//!   (`layer < first_shared`) resolve to and bind only themselves; shared layers bind a same-kind
//!   unshared donor below `first_shared` (when `first_shared > 0`).
//! - Sliding-window ring bounds (`g4l_ring_ok`): two-sided bounds ensuring `ring` holds at least
//!   `window + max(max_rows, 1) - 1` (plain/DFlash) or `window + max_rows + 1` (Assistant) and
//!   at most the kernel's `max_ring`.
//! - Exclusive job admission (`g4l_job_exclusive`): requests carrying images or audio run
//!   exclusively on engines sharing media buffers across lanes.
//! - Lane admission rule (`g4l_lanes_allowed`): calibration loads with shared state and unsupported
//!   drafters refuse multi-lane serving; K=0, Assistant, and DFlash admit lanes.

/// Which layer holds the KV buffers read by `layer`: unshared layers (`layer < first_shared`)
/// use their own index `layer`; shared layers delegate to `shared_src`.
#[inline]
pub fn g4l_kv_source(layer: u64, first_shared: u64, shared_src: u64) -> u64 {
    if ((layer) < (first_shared)) { layer } else { shared_src }
}

/// Whether layer `layer` may bind KV buffer source `src` given `first_shared` and `same_kind`:
/// both layers must have matching attention kind (`same_kind`), unshared layers (`layer < first_shared`)
/// bind only themselves, and shared layers (`layer >= first_shared`) bind an unshared source (`src < first_shared`).
#[inline]
pub fn g4l_kv_source_valid(layer: u64, first_shared: u64, src: u64, same_kind: bool) -> bool {
    ((same_kind) && (if ((layer) < (first_shared)) { ((src) == (layer)) } else { ((src) < (first_shared)) }))
}

#[inline]
pub fn g4l_ring_ok(ring: u64, window: u64, max_rows: u64, is_assist: bool, max_ring: u64) -> bool {
    match is_assist {
        true => ((((((window) <= (ring))) && (((max_rows) < ((ring).saturating_sub(window)))))) && (((ring) <= (max_ring)))),
        false => ((((((window) <= (ring))) && ((((max_rows).saturating_sub(1_u64)) <= ((ring).saturating_sub(window)))))) && (((ring) <= (max_ring)))),
    }
}

/// Whether a queued request must run exclusively (take the card alone in lane mode).
/// The first argument (`has_images`) means the request's images require exclusive admission
/// (today: images present); the second (`has_audio`) means its audio requires exclusive admission
/// (today: audio present).
#[inline]
pub fn g4l_job_exclusive(has_images: bool, has_audio: bool) -> bool {
    ((has_images) || (has_audio))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum G4LaneDrafter {
    G4LdNone,
    G4LdAssist,
    G4LdDFlash,
    G4LdOther,
}

/// Whether a Gemma 4 load may serve more than one lane concurrently (`--parallel > 1`).
/// Calibration loads with shared engine-wide accumulators and unsupported drafters run single-stream;
/// plain K=0, Assistant, and DFlash admit concurrent lanes.
#[inline]
pub fn g4l_lanes_allowed(shared_calib_state: bool, drafter: G4LaneDrafter) -> bool {
    match (shared_calib_state, drafter) {
        (true, _) => false,
        (false, G4LaneDrafter::G4LdOther) => false,
        (false, G4LaneDrafter::G4LdNone) => true,
        (false, G4LaneDrafter::G4LdAssist) => true,
        (false, G4LaneDrafter::G4LdDFlash) => true,
    }
}

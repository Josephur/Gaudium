//! Whether the next drafted step may be submitted before the last result is read.

/// Permission to submit from the host before collecting the preceding speculative result.
/// Budget, stream depth and device bindings are checked separately by the caller.
#[inline]
pub fn spec_submit_ready(defer: bool, pending: bool) -> bool {
    match pending {
        false => true,
        true => (!(defer)),
    }
}

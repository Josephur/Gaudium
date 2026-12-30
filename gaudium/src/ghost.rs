//! Ghost drafts (`--ghost-drafts`): the drafts a speculative step verifies, handed to the server
//! while the step runs, so a streamed reply that asked can show them ahead of its text.
//!
//! This is observation only. The engine uses the host's verify inputs when available, or
//! reads the finished block on the copy stream beside the launch that reads it. The readout
//! never feeds back into generation. The decision crate (`gaudium/decisions/src/ghost.rs`, [`rows`])
//! bounds the rows shown.

use std::sync::Arc;

/// The drafts of one step, as the engine hands them over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GhostDraft {
    /// The drafts the step verifies, in order (row 1 onward of its block), at most
    /// [`rows`] of them.
    pub ids: Vec<i32>,
    /// The step's verify width (the drafts it verifies, shown or not).
    pub width: u64,
    /// The step collected just before this one has not been reported yet (its report follows),
    /// so this draft goes out with that report. `false`: every step so far was reported, the
    /// draft goes out at once.
    pub before_report: bool,
}

impl GhostDraft {
    /// What is shown of a step that verifies `drafts` and is launched now, for a request that takes
    /// at most `room` more tokens (`None`: nothing).
    pub(crate) fn of(drafts: &[i32], room: u64) -> Option<Self> {
        let width = drafts.len() as u64;
        let count = rows(width, width, room, width + 1) as usize;
        (count > 0).then(|| Self { ids: drafts[..count].to_vec(), width, before_report: false })
    }
}

/// A request's ghost-draft readout: the engine calls it once per speculative step whose drafts
/// it read, on its own thread, either around launch or between the preceding step's tokens
/// and its report.
#[derive(Clone)]
pub struct GhostTap {
    sink: Arc<dyn Fn(&GhostDraft) + Send + Sync>,
}

impl std::fmt::Debug for GhostTap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GhostTap")
    }
}

impl GhostTap {
    pub fn new(sink: impl Fn(&GhostDraft) + Send + Sync + 'static) -> Self {
        Self {
            sink: Arc::new(sink),
        }
    }

    pub fn emit(&self, d: &GhostDraft) {
        (self.sink)(d)
    }

    /// Preview a linear verify step with no report pending. `inputs` is the exact host
    /// slice for this launch, including the anchor and excluding unused block capacity.
    pub(crate) fn preview_inputs(&self, inputs: &[i32], room: u64) {
        if let Some(d) = GhostDraft::of(inputs.get(1..).unwrap_or_default(), room) {
            self.emit(&d);
        }
    }
}

/// The drafts of a step that are read back and shown (rows 1 ..= the result of its block): the
/// decision crate's [`crate::decisions::ghost_rows`]. `width` = the drafts the step verifies, `cap`
/// = the drafts it may accept, `room` = the tokens the request may still generate, `block` = the
/// ids its block buffer holds (the anchor row included).
pub fn rows(width: u64, cap: u64, room: u64, block: u64) -> u64 {
    crate::decisions::ghost_rows(width, cap, room, block)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Today's window: the narrowest of the width, the accept cap, the room left and the block's
    /// draft rows (the laws only bound it; this pins the current choice).
    #[test]
    fn rows_is_the_narrowest_bound() {
        assert_eq!(rows(15, 15, 100, 16), 15);
        assert_eq!(rows(15, 4, 100, 16), 4);
        assert_eq!(rows(15, 15, 3, 16), 3);
        assert_eq!(rows(15, 15, 100, 8), 7);
        assert_eq!(rows(0, 15, 100, 16), 0);
        assert_eq!(rows(7, 7, 7, 0), 0);
    }

    #[test]
    fn host_preview_skips_the_anchor_and_preserves_verify_width_on_a_short_tail() {
        let (tx, rx) = std::sync::mpsc::channel();
        let tap = GhostTap::new(move |d| tx.send(d.clone()).unwrap());
        let block = [90, 11, 12, 13, 14];
        tap.preview_inputs(&block[..3], 9);
        tap.preview_inputs(&block, 1);
        for (width, ids) in [(2, vec![11, 12]), (4, vec![11])] {
            assert_eq!(
                rx.try_recv().unwrap(),
                GhostDraft {
                    ids,
                    width,
                    before_report: false,
                }
            );
        }
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn host_preview_sends_nothing_without_drafts_or_room() {
        let tap = GhostTap::new(|_| panic!("unexpected preview"));
        tap.preview_inputs(&[], 10);
        tap.preview_inputs(&[90], 10);
        tap.preview_inputs(&[90, 11], 0);
    }

    #[test]
    fn a_tap_hands_each_draft_to_its_sink() {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let s2 = Arc::clone(&seen);
        let tap = GhostTap::new(move |d| s2.lock().unwrap().push(d.clone()));
        let d = GhostDraft {
            ids: vec![5, 6],
            width: 7,
            before_report: true,
        };
        tap.clone().emit(&d);
        assert_eq!(*seen.lock().unwrap(), vec![d]);
    }
}

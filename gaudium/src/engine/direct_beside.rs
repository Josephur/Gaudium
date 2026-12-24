//! What several lanes have room for beside their context, and what images would take of it.
use super::{mem_report::MemReport, EngineConfig};

/// What the plan of several lanes has beside their context and the drafter, which only make it faster.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Beside {
    /// Prompt positions kept for each lane, of so many asked for.
    pub(crate) kept: u64,
    pub(crate) asked: u64,
    /// The rows of the prompt tiles above 64 rows.
    pub(crate) tiles: Vec<u64>,
    /// The steps of the lanes add in the order of the prompt tiles.
    pub(crate) ordered: bool,
    /// Something of this found no room, so a smaller load may have more.
    pub(crate) short: bool,
    /// Bytes of the image and audio encoders.
    pub(crate) encoders: u64,
}

impl Beside {
    /// For a load of `asked` settled to `got` (`direct_lanes::lanes_config`) with the prompt `tiles` of its plan.
    /// `may`: the model has the widest ones at this context.
    pub(crate) fn of(asked: &EngineConfig, got: &EngineConfig, may: bool, tiles: &[u64], report: &MemReport) -> Self {
        let keeps = asked.prefix_slots > 0 || asked.prompt_store.is_some();
        Self {
            kept: got.prefix_slots,
            asked: if keeps { asked.prefix_slots } else { 0 },
            tiles: tiles.iter().copied().filter(|&t| t > 64).collect(),
            ordered: true,
            short: keeps && got.prefix_slots == 0 || may && got.direct_tall != Some(true),
            encoders: report.bytes_of(&["vision", "audio"]),
        }
    }

    /// What `other`, the same load without images, has and this one gave up for them: its last kept
    /// prompt position, a wide prompt tile, the order its steps add in.
    // TODO(rusty-bends-overhaul): empty if and only if this load reads every prompt as fast as `other`
    // and in the same order.
    pub(crate) fn gave_up(&self, other: &Self) -> Vec<String> {
        let tiles = other.tiles.iter().filter(|t| !self.tiles.contains(t)).map(|t| format!("its {t}-row prompt tiles"));
        let kept = (self.kept == 0 && other.kept > 0).then(|| match other.kept {
            1 => "the prompt position each lane keeps for the next request".to_string(),
            n => format!("all {n} prompt positions each lane keeps for the next request"),
        });
        let order = (other.ordered && !self.ordered).then(|| "the room its steps need to add in the order of the prompt tiles".to_string());
        kept.into_iter().chain(tiles).chain(order).collect()
    }
    /// What the encoders take while the lanes keep fewer prompt positions than asked for: a follow-up of
    /// an older request may then read more of its chat again.
    pub(crate) fn fewer_kept(&self) -> Option<String> {
        (self.encoders > 0 && self.kept < self.asked).then(|| {
            format!("take {:.2} GiB of card memory, and each lane keeps {} of {} prompt positions", super::direct_hbm::gib(self.encoders), self.kept, self.asked)
        })
    }
}

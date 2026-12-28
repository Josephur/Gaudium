//! How a request ends and what it leaves: the refusal that ends it alone, the stop of a lane, and the rows that are dropped or cleared behind it.

use super::*;

/// Why a request cannot be served although the card is well: it ends with this, and the other lanes
/// go on. Any other error of a [`LaneEngine`] ends the session.
#[derive(Debug)]
pub(in crate::engine) struct Refused(pub String);

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Refused {}

impl<E> LaneCard<'_, E> {
    /// The text of the engine's error `e` with the place it arose in, for the driver.
    pub(super) fn told(&mut self, place: std::fmt::Arguments<'_>, e: Box<dyn std::error::Error>) -> String {
        let failed = Failed::from(e).at(place);
        let text = failed.to_string();
        *self.failed = Some(failed);
        text
    }
}

/// The error whose text the driver gave back.
// TODO(rusty-bends-overhaul): an error is of the kind of the engine's only if it is that one.
pub(super) fn kind_of(text: String, failed: Option<Failed>) -> Box<dyn std::error::Error> {
    failed.filter(|f| f.to_string() == text).map_or_else(|| text.into(), Into::into)
}

impl LaneLoop {
    /// Drops what the lanes keep whose rows the last work of the engine left with values that are not finite
    /// ([`LaneEngine::spoiled`]). One without a request gets them cleared, the others when their next starts.
    // TODO(rusty-bends-overhaul): behind the call that ran such a step or tile no other lane, shelf, host
    // memory or file takes a row or a state of that lane, and every other lane keeps its own.
    pub(super) fn drop_spoiled(&mut self, engine: &mut impl LaneEngine) -> Result<()> {
        for lane in engine.spoiled() {
            self.steer_taint(lane);
            let begun = self.tiles.as_ref().and_then(|t| t.pre.get(lane)?.as_ref()).is_some_and(|p| p.begun);
            if !begun && self.slots.get(lane).is_some_and(Option::is_none) {
                engine.clear_lane(lane)?;
            }
        }
        Ok(())
    }

    /// Taints `lane` after a live steering dose change mid-request, or a row that is not finite, so its
    /// rows are dropped from its table and never enter shelves, host RAM, or disk.
    // TODO(rusty-bends-overhaul): tainting `lane` drops only `lane`'s pending fetch, active run,
    // held table and unsaved host state; every other lane, every shelf and every other host/disk
    // entry stays intact.
    pub(in crate::engine) fn steer_taint(&mut self, lane: usize) {
        if lane >= self.tainted.len() {
            return;
        }
        self.tainted[lane] = true;
        if let Some((_, st, fetch)) = self.waiting.iter_mut().find(|w| w.0 == lane) {
            *fetch = None;
            st.params.cache_prompt = false;
        }
        if let Some(t) = &mut self.tiles {
            if let Some(p) = t.pre.get_mut(lane).and_then(Option::as_mut) {
                p.lane.params.cache_prompt = false;
            }
            if let Some(r) = &mut t.reuse {
                r.forget(lane);
            }
            t.deferred_end[lane] = 0;
        }
    }
    pub(in crate::engine) fn clear(&mut self, engine: &mut impl LaneEngine) {
        (0..self.slots.len()).for_each(|lane| engine.tell(LaneEvent::Ends { lane }));
        engine.lanes_cleared();
        self.waiting.clear();
        self.tainted.fill(false);
        self.verdicts.clear();
        for s in &mut self.slots {
            *s = None;
        }
        if let Some(t) = &mut self.tiles {
            for lane in 0..t.pre.len() {
                if t.pre[lane].take().is_some_and(|p| p.begun) {
                    engine.prompt_dropped(lane);
                    if let Some(r) = &mut t.reuse {
                        r.forget(lane);
                    }
                }
            }
            *t = Tiles { pace: t.pace, ..Tiles::new(self.slots.len(), t.reuse.take()) };
        }
    }
    /// The request of lane `lane` ends without its next token.
    // TODO(rusty-bends-overhaul): behind scores that are not finite the lane keeps no row, no position and
    // no copy of the request, and the other lanes do not notice, or no lane goes on at all: no request ever
    // runs on a card where such a value may lie and nobody clears it.
    pub(super) fn stop_lane(
        &mut self,
        engine: &mut impl LaneEngine,
        lane: usize,
        why: Stopped,
        dones: &mut Vec<(usize, crate::engine::GenReport)>,
        refused: &mut Vec<(usize, String)>,
    ) -> Result<()> {
        if matches!(why, Stopped::Refused(_)) && !engine.clears() {
            return Err(Failed::not_finite_on(lane, self.doubt || !refused.is_empty() || self.unseen_beside(lane)).into());
        }
        self.doubt = true;
        let st = self.slots[lane].take().ok_or("a stopped lane holds no request")?;
        let method = engine.method_of(&st.params);
        self.tainted[lane] = false;
        engine.lane_ended(lane);
        engine.lane_fault()?;
        if let Some(t) = &mut self.tiles {
            let had_deferred = std::mem::take(&mut t.deferred_end[lane]) > 0;
            if let Some(reuse) = &mut t.reuse {
                if had_deferred || matches!(&why, Stopped::Refused(_)) {
                    reuse.forget(lane);
                }
            }
            t.table.finish(lane).and_then(|()| t.table.release(lane)).map_err(|e| format!("lanes: {e}"))?;
        }
        match why {
            Stopped::ByParent => dones.push((lane, st.finish(method, false, true))),
            Stopped::Refused(why) => refused.push((lane, why.into())),
        }
        Ok(())
    }
}

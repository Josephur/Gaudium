//! The context a server is configured with (`--max-ctx`, or a model's `--model-ctx`) is the total
//! budget of that model. A model served in several slots (lanes) splits it evenly: each slot
//! gets `total / slots` positions, rounded down to whole K/V chunks. One slot keeps the whole
//! budget. The slots are the lanes the model really gets ([`super::resolved_lanes`]), not the
//! `--parallel` asked for: a model that falls back to one lane keeps its whole context. The split
//! happens here, once: [`super::served_max_ctx`] and the Direct alias checks read the per-slot
//! context from [`CtxBudget::per_slot`], and nothing divides it again.
//!
//! The arithmetic decision and upper-bound checks live in [`gaudium_base::ctx_budget`] (backed by
//! the proved OpenRattle contract `rt/src/safety/ctx_budget.rt` under `--features rattle`, with
//! the comparable Rust control retained); this module owns the server configuration lookup and
//! host-boundary formatting.

use gaudium_base::ctx_budget::{split_ctx_budget, CtxSplit};

use super::{ServerConfig, KV_CHUNK};

/// A model's configured context: the total budget and the slots it is split over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CtxBudget {
    /// `--model-ctx <id>=N`, else `--max-ctx`.
    pub total: u64,
    /// The lanes the model is served with (at least 1).
    pub slots: u64,
}

impl CtxBudget {
    /// The budget of model `id` over the lanes it is served with.
    pub(crate) fn of(cfg: &ServerConfig, id: &str) -> Self {
        Self {
            slots: super::resolved_lanes(cfg, id),
            ..Self::asked(cfg, id)
        }
    }

    /// The budget of model `id` over the lanes asked for (`--parallel <id>=N`, else
    /// `--parallel`): only for the lane decision itself, which cannot depend on its own result.
    pub(crate) fn asked(cfg: &ServerConfig, id: &str) -> Self {
        let own = cfg.per_model.iter().find(|(k, _)| k == id).map(|(_, o)| o);
        Self {
            total: own.and_then(|o| o.max_ctx).unwrap_or(cfg.max_ctx),
            slots: own.and_then(|o| o.parallel).unwrap_or(cfg.parallel).max(1),
        }
    }

    /// The arithmetic split decision for this budget over [`KV_CHUNK`]-token chunks.
    pub(crate) fn split(self) -> CtxSplit {
        split_ctx_budget(self.total, self.slots, KV_CHUNK)
    }

    /// The context of one slot. One slot keeps the whole budget (the start aligns it to whole
    /// K/V chunks as before); several split it evenly in whole K/V chunks, so their sum never
    /// exceeds the budget. A budget too small for one chunk per slot is refused with a setting
    /// that works (or without a numeric target when `slots * KV_CHUNK` exceeds `u64::MAX`).
    // TODO(rusty-bends-overhaul): slots > 1 => per_slot is a positive multiple of KV_CHUNK and
    // per_slot * slots <= total; slots <= 1 => per_slot == total.
    pub(crate) fn per_slot(self) -> Result<u64, String> {
        match self.split() {
            CtxSplit::Single { per_slot }
            | CtxSplit::Exact { per_slot, .. }
            | CtxSplit::Uneven { per_slot, .. } => Ok(per_slot),
            CtxSplit::TooSmall { min_budget: Some(min) } => Err(format!(
                "a context of {} tokens split over {} parallel slots leaves less than {KV_CHUNK} tokens per slot: the context is the total for all slots, so set it to at least {min} (--max-ctx, or --model-ctx <id>=N)",
                self.total, self.slots
            )),
            CtxSplit::TooSmall { min_budget: None } => Err(format!(
                "a context of {} tokens split over {} parallel slots leaves less than {KV_CHUNK} tokens per slot: the context is the total for all slots, and {} slots of {KV_CHUNK} tokens exceed the maximum context budget (use fewer parallel slots)",
                self.total, self.slots, self.slots
            )),
            CtxSplit::InvalidChunk => Err(format!(
                "a context of {} tokens split over {} parallel slots requires a positive K/V chunk size",
                self.total, self.slots
            )),
        }
    }

    /// For a split that leaves part of the budget unused (whole K/V chunks per slot): the unused
    /// tokens, the nearest exact budget below, and the nearest exact budget above when it fits in
    /// `u64` (`None` when `used + slots * KV_CHUNK` would exceed `u64::MAX`).
    #[cfg(test)]
    pub(crate) fn uneven(self) -> Option<(u64, u64, Option<u64>)> {
        match self.split() {
            CtxSplit::Uneven { unused, used, above, .. } => Some((unused, used, above)),
            _ => None,
        }
    }

    /// The start-log line of an admitted split, using the same context each slot gets from the load.
    pub(crate) fn log_line(self, id: &str, served: u64) -> Option<String> {
        let split = self.split();
        let requested = match split {
            CtxSplit::Exact { per_slot, .. } | CtxSplit::Uneven { per_slot, .. } => per_slot,
            _ => return None,
        };
        if served != requested {
            let total = served.saturating_mul(self.slots);
            return Some(format!(
                "[server] model '{id}': context {total} tokens in total, {} parallel slots of {served} tokens each ({} tokens configured)",
                self.slots, self.total
            ));
        }
        let mut line = format!(
            "[server] model '{id}': context {} tokens in total, {} parallel slots of {served} tokens each",
            self.total, self.slots
        );
        if let CtxSplit::Uneven { used, unused, above, .. } = split {
            match above {
                Some(above) => line.push_str(&format!(
                    " ({unused} tokens of the budget unused: a slot holds whole chunks of {KV_CHUNK}; {used} or {above} splits exactly)"
                )),
                None => line.push_str(&format!(
                    " ({unused} tokens of the budget unused: a slot holds whole chunks of {KV_CHUNK}; {used} splits exactly)"
                )),
            }
        }
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gaudium_base::ctx_budget::split_ctx_budget_in_rust;

    fn b(total: u64, slots: u64) -> CtxBudget {
        CtxBudget { total, slots }
    }

    #[test]
    fn one_slot_keeps_the_budget_and_several_split_it_in_whole_chunks() {
        assert_eq!(b(1_048_576, 1).per_slot(), Ok(1_048_576));
        assert_eq!(b(1_048_576, 4).per_slot(), Ok(262_144));
        assert_eq!(b(253_952, 2).per_slot(), Ok(126_976));
        // uneven: rounded down to whole chunks, never above the budget
        assert_eq!(b(1_000_000, 3).per_slot(), Ok(331_776));
        assert_eq!(b(1_000_000, 3).uneven(), Some((4_672, 995_328, Some(1_007_616))));
        assert_eq!(b(1_048_576, 4).uneven(), None);
        assert_eq!(b(4096, 1).uneven(), None);
        // a single slot is left to the start's own alignment
        assert_eq!(b(5000, 1).per_slot(), Ok(5000));
        // zero cases: single/zero slot keeps total; multi-slot zero total refuses cleanly
        assert_eq!(b(0, 0).per_slot(), Ok(0));
        assert_eq!(b(0, 1).per_slot(), Ok(0));
        assert_eq!(b(5000, 0).per_slot(), Ok(5000));
        assert_eq!(b(0, 1).uneven(), None);
        assert_eq!(b(0, 0).log_line("m", 0), None);
        assert!(b(0, 2).per_slot().unwrap_err().contains("at least 8192"));
        assert_eq!(b(0, 2).uneven(), None);
        assert_eq!(b(0, 2).log_line("m", 0), None);
        for total in (0..=200_000u64).step_by(997) {
            for slots in 1..=16u64 {
                if let Ok(per) = b(total, slots).per_slot() {
                    if slots > 1 {
                        assert!(per > 0 && per % KV_CHUNK == 0 && per * slots <= total);
                        assert!((per + KV_CHUNK) * slots > total, "{total}/{slots}: {per} not the largest");
                    }
                } else {
                    assert!(slots > 1 && total < slots * KV_CHUNK);
                }
            }
        }
    }

    /// The Web UI previews the same split before a load (`ui/js/lib/setup.js` `slotContext`,
    /// checked against this table in `ui/test/setup.test.mjs`).
    #[test]
    fn the_shared_split_table_matches_the_server() {
        let cases =
            crate::json::parse_json(include_str!("../../tests/data/server/ctx_split.json")).unwrap();
        let cases = cases.as_array().unwrap();
        assert!(cases.len() >= 8);
        for c in cases {
            let (total, slots) = (c.get("total").unwrap().as_u64().unwrap(), c.get("slots").unwrap().as_u64().unwrap());
            let want = c.get("per_slot").and_then(|v| v.as_u64());
            assert_eq!(b(total, slots).per_slot().ok(), want, "{total} over {slots}");
        }
    }

    #[test]
    fn a_budget_below_one_chunk_per_slot_is_refused_with_a_working_setting() {
        let e = b(8192, 4).per_slot().unwrap_err();
        assert_eq!(
            e,
            "a context of 8192 tokens split over 4 parallel slots leaves less than 4096 tokens per slot: the context is the total for all slots, so set it to at least 16384 (--max-ctx, or --model-ctx <id>=N)"
        );
        assert!(b(16_384, 4).per_slot().is_ok());
    }

    #[test]
    fn the_log_names_the_total_the_slots_and_an_exact_split() {
        assert_eq!(b(65_536, 1).log_line("m", 65_536), None);
        let l = b(1_048_576, 4).log_line("m", 262_144).unwrap();
        assert_eq!(
            l,
            "[server] model 'm': context 1048576 tokens in total, 4 parallel slots of 262144 tokens each"
        );
        let u = b(1_000_000, 3).log_line("m", 331_776).unwrap();
        assert_eq!(
            u,
            "[server] model 'm': context 1000000 tokens in total, 3 parallel slots of 331776 tokens each (4672 tokens of the budget unused: a slot holds whole chunks of 4096; 995328 or 1007616 splits exactly)"
        );
    }

    #[test]
    fn near_u64_max_and_extreme_slot_counts_never_overflow_or_wrap_suggestions() {
        // u64::MAX over 2 slots: next exact split (used + 8192) exceeds u64::MAX.
        let per_max_2 = (u64::MAX / 2 / KV_CHUNK) * KV_CHUNK;
        let used_max_2 = per_max_2 * 2;
        assert_eq!(b(u64::MAX, 2).per_slot(), Ok(per_max_2));
        assert_eq!(b(u64::MAX, 2).uneven(), Some((u64::MAX - used_max_2, used_max_2, None)));
        let line = b(u64::MAX, 2).log_line("m", per_max_2).unwrap();
        assert!(line.contains(&format!("{used_max_2} splits exactly)")), "{line}");
        assert!(!line.contains(" or 0 "), "{line}");

        // One step lower: the next exact split fits at `used_max_2` and is suggested.
        let below = used_max_2 - 1;
        let per_below = (below / 2 / KV_CHUNK) * KV_CHUNK;
        let used_below = per_below * 2;
        assert_eq!(
            b(below, 2).uneven(),
            Some((below - used_below, used_below, Some(used_max_2)))
        );
        let line_below = b(below, 2).log_line("m", per_below).unwrap();
        assert!(
            line_below.contains(&format!("{used_below} or {used_max_2} splits exactly)")),
            "{line_below}"
        );

        // Extreme slot count where `slots * KV_CHUNK` still fits vs overflows u64.
        let max_slots = u64::MAX / KV_CHUNK;
        let exact_min = max_slots * KV_CHUNK;
        let err_fit = b(8192, max_slots).per_slot().unwrap_err();
        assert!(err_fit.contains(&format!("at least {exact_min}")), "{err_fit}");
        assert_eq!(b(exact_min, max_slots).per_slot(), Ok(KV_CHUNK));
        assert_eq!(b(exact_min, max_slots).uneven(), None);

        for slots in [max_slots + 1, u64::MAX] {
            let err = b(8192, slots).per_slot().unwrap_err();
            assert!(err.contains("exceed the maximum context budget"), "{err}");
            assert!(!err.contains("at least "), "{err}");
            assert!(b(u64::MAX, slots).per_slot().is_err());
            assert_eq!(b(u64::MAX, slots).uneven(), None);
            assert_eq!(b(u64::MAX, slots).log_line("m", KV_CHUNK), None);
        }

        // Single-slot near u64::MAX stays untouched.
        assert_eq!(b(u64::MAX, 1).per_slot(), Ok(u64::MAX));
        assert_eq!(b(u64::MAX, 1).uneven(), None);
        assert_eq!(b(u64::MAX, 1).log_line("m", u64::MAX), None);
    }

    #[test]
    fn host_budget_matches_comparable_rust_control_on_boundaries() {
        let max_slots = u64::MAX / KV_CHUNK;
        for (total, slots) in [
            (0, 0),
            (0, 1),
            (0, 2),
            (5000, 1),
            (8192, 4),
            (16_384, 4),
            (1_000_000, 3),
            (1_048_576, 4),
            (u64::MAX - 8192, 2),
            (u64::MAX - 8191, 2),
            (u64::MAX, 2),
            (u64::MAX, 3),
            (8192, max_slots),
            (8192, max_slots + 1),
            (u64::MAX, max_slots + 1),
            (u64::MAX, u64::MAX),
        ] {
            let got = b(total, slots).split();
            let control = split_ctx_budget_in_rust(total, slots, KV_CHUNK);
            assert_eq!(got, control, "{total}/{slots}");
            #[cfg(feature = "rattle")]
            assert_eq!(
                got,
                gaudium_base::ctx_budget::split_ctx_budget_in_rattle(total, slots, KV_CHUNK),
                "rattle control mismatch for {total}/{slots}"
            );
        }
    }
}

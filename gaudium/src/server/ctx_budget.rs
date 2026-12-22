//! The context a server is configured with (`--max-ctx`, or a model's `--model-ctx`) is the total
//! budget of that model. A model served in several slots (lanes) splits it evenly: each slot
//! gets `total / slots` positions, rounded down to whole K/V chunks. One slot keeps the whole
//! budget. The slots are the lanes the model really gets ([`super::resolved_lanes`]), not the
//! `--parallel` asked for: a model that falls back to one lane keeps its whole context. The split
//! happens here, once: [`super::served_max_ctx`] and the Direct alias checks read the per-slot
//! context from [`CtxBudget::per_slot`], and nothing divides it again.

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

    /// The context of one slot. One slot keeps the whole budget (the start aligns it to whole
    /// K/V chunks as before); several split it evenly in whole K/V chunks, so their sum never
    /// exceeds the budget. A budget too small for one chunk per slot is refused with a setting
    /// that works.
    // TODO(rusty-bends-overhaul): slots > 1 => per_slot is a positive multiple of KV_CHUNK and
    // per_slot * slots <= total; slots <= 1 => per_slot == total.
    pub(crate) fn per_slot(self) -> Result<u64, String> {
        if self.slots <= 1 {
            return Ok(self.total);
        }
        let per = self.total / self.slots / KV_CHUNK * KV_CHUNK;
        if per == 0 {
            return Err(format!(
                "a context of {} tokens split over {} parallel slots leaves less than {KV_CHUNK} tokens per slot: the context is the total for all slots, so set it to at least {} (--max-ctx, or --model-ctx <id>=N)",
                self.total,
                self.slots,
                self.slots * KV_CHUNK
            ));
        }
        Ok(per)
    }

    /// For a split that leaves part of the budget unused (whole K/V chunks per slot): the unused
    /// tokens and the nearest budgets below and above that split exactly.
    pub(crate) fn uneven(self) -> Option<(u64, u64, u64)> {
        let per = self.per_slot().ok().filter(|_| self.slots > 1)?;
        let used = per * self.slots;
        (used != self.total).then(|| (self.total - used, used, used + self.slots * KV_CHUNK))
    }

    /// The start-log line of a split budget (`None` for one slot).
    pub(crate) fn log_line(self, id: &str) -> Option<String> {
        let per = self.per_slot().ok().filter(|_| self.slots > 1)?;
        let mut line = format!(
            "[server] model '{id}': context {} tokens in total, {} parallel slots of {per} tokens each",
            self.total, self.slots
        );
        if let Some((unused, below, above)) = self.uneven() {
            line.push_str(&format!(
                " ({unused} tokens of the budget unused: a slot holds whole chunks of {KV_CHUNK}; {below} or {above} splits exactly)"
            ));
        }
        Some(line)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(b(1_000_000, 3).uneven(), Some((4_672, 995_328, 1_007_616)));
        assert_eq!(b(1_048_576, 4).uneven(), None);
        assert_eq!(b(4096, 1).uneven(), None);
        // a single slot is left to the start's own alignment
        assert_eq!(b(5000, 1).per_slot(), Ok(5000));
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
        assert!(e.contains("at least 16384"), "{e}");
        assert!(b(16_384, 4).per_slot().is_ok());
    }

    #[test]
    fn the_log_names_the_total_the_slots_and_an_exact_split() {
        assert_eq!(b(65_536, 1).log_line("m"), None);
        let l = b(1_048_576, 4).log_line("m").unwrap();
        assert!(l.contains("1048576 tokens in total, 4 parallel slots of 262144"), "{l}");
        let u = b(1_000_000, 3).log_line("m").unwrap();
        assert!(u.contains("4672 tokens of the budget unused") && u.contains("995328 or 1007616"), "{u}");
    }
}

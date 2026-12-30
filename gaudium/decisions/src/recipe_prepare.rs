//! When a recipe may be prepared while the card is idle.

#[inline]
pub fn recipe_idle_starts(ready: bool, active: u64, waiting: u64, lanes: u64, claims: u64, save: bool, prefill: bool, owns: bool, external: bool, stopping: bool, quiet: bool) -> bool {
    ((ready) && (((((active) == (0_u64))) && (((((waiting) == (0_u64))) && (((((lanes) == (0_u64))) && (((((claims) == (0_u64))) && ((((!(save))) && ((((!(prefill))) && (((owns) && ((((!(external))) && ((((!(stopping))) && (quiet))))))))))))))))))))
}

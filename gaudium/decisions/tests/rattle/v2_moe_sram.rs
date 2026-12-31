//! `v2_moe_sram`: V2 `SRAM-B` bank bounds, 2-row FP8 route words, and Compact Mode 3 run-table chunking.
use super::{alike, near, num, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::v2_moe_sram as rt;

#[test]
fn v2_moe_sram_decisions_match_rattle() {
    let (mut d, mut seen) = (Dice(0x1527), Reached::default());
    for _ in 0..60_000 {
        let sram = [48 << 20, 0, num(&mut d)][d.below(3)];
        let barrier = [2 << 20, 0, near(&mut d, sram)][d.below(3)];
        let arena = [46 << 20, 42 << 20, sram.saturating_sub(barrier), num(&mut d)][d.below(4)];
        let raw_bank = [23 << 20, 21 << 20, arena / 2, near(&mut d, arena / 2), num(&mut d)][d.below(5)];
        let bank = if d.below(2) == 0 { raw_bank & !255 } else { raw_bank };
        let fit = alike(
            || v::v2_moe_sram_banks_fit(sram, barrier, arena, bank),
            || rt::sram_banks_fit(sram, barrier, arena, bank),
        );
        seen.answer(["banks fit", "banks refused", "banks overflow"], fit);

        let slot_rows = [0u32, 1, 16, 32, 64, 65, d.below(80) as u32, num(&mut d) as u32][d.below(8)];
        let used = [0u32, 1, slot_rows, slot_rows.saturating_add(1), d.below(70) as u32][d.below(5)];
        let w_exp = [0u32, 1, 2, 3, 6, 7, d.below(10) as u32, num(&mut d) as u32][d.below(8)];
        let bank_slot = [0u32, w_exp.saturating_sub(1), w_exp, d.below(8) as u32][d.below(4)];
        let rw = alike(
            || v::v2_moe_route_word(used, slot_rows, bank_slot, w_exp),
            || rt::route_word(used, slot_rows, bank_slot, w_exp),
        );
        seen.note("route word zero", rw == Some(0));
        seen.note("route word active", rw.is_some_and(|w| w > 0));
        seen.note("route word refused", rw.is_none());

        let runs_pw = [0u32, 1, 4, 6, 8, 9, 512, num(&mut d) as u32][d.below(8)];
        let pass = [0u32, 1, 2, 512, num(&mut d) as u32][d.below(5)];
        let cap = [0u32, 64, 510, 512, near(&mut d, u64::from(pass)) as u32][d.below(5)];
        let mw = alike(
            || v::v2_moe_max_waves_per_dag(runs_pw, pass, cap),
            || rt::max_waves_per_dag(runs_pw, pass, cap),
        );
        seen.note("max waves fit", mw.is_some());
        seen.note("max waves refused", mw.is_none());

        let small = d.below(4) != 0;
        let pick32 = |d: &mut Dice, hi: usize| {
            if small {
                d.below(hi) as u32
            } else {
                num(d) as u32
            }
        };
        let waves = pick32(&mut d, 400);
        let w = [0u32, 1, 2, 3, 6, pick32(&mut d, 16)][d.below(6)];
        let c1 = [1u32, 3, 4, 6, 7, pick32(&mut d, 16)][d.below(6)];
        let c2 = [1u32, 2, pick32(&mut d, 16)][d.below(3)];
        let cw = alike(
            || v::v2_moe_chunk_route_words(waves, w, c1, c2),
            || rt::chunk_route_words(waves, w, c1, c2),
        );
        seen.note("chunk route words", cw.is_some());
        seen.note("chunk route words overflow", cw.is_none());

        let bp = pick32(&mut d, 512);
        let wave = if waves > 0 && d.below(2) == 0 {
            d.below(waves as usize) as u32
        } else {
            pick32(&mut d, 420)
        };
        let is_w2 = d.below(2) == 0;
        let off = alike(
            || v::v2_moe_wave_route_off(bp, wave, waves, w, c1, c2, is_w2),
            || rt::wave_route_off(bp, wave, waves, w, c1, c2, is_w2),
        );
        seen.note("wave route off ok", off.is_some());
        seen.note("wave route off refused", off.is_none());

        let cap_choices = [
            0u32,
            0x07ff,
            0x07ff | (1 << 11),
            0x07ff | (1 << 12),
            0x07ff | (1 << 11) | (1 << 12),
            0x07ff | (1 << 11) | (1 << 12) | (1 << 14),
            0x7fff,
            num(&mut d) as u32,
        ];
        let c0 = cap_choices[d.below(cap_choices.len())];
        let c1 = cap_choices[d.below(cap_choices.len())];
        let sr = [0u32, 1, 16, 32, 33, 64, 65, num(&mut d) as u32][d.below(8)];
        let sup = alike(
            || v::v2_moe_pair_supports_compact(c0, c1, sr),
            || rt::pair_supports_compact(c0, c1, sr),
        );
        seen.note("pair supports compact", sup);
        seen.note("pair refuses compact", !sup);
    }
    seen.each_at_least(500);
}

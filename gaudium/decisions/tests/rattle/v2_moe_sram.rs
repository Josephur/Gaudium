//! `v2_moe_sram`: V2 `SRAM-B` bank bounds, 2-row FP8 route words, and Compact Mode 3 run-table chunking.
use super::{alike, near, num, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::v2_moe_sram as rt;

#[test]
fn v2_moe_secondary_reserves_match_rattle() {
    let edges = [0, 1, 511, 512, 513, 2048, u64::MAX - 1, u64::MAX];
    for free in edges {
        for pages in edges {
            for total in edges {
                for extent in edges {
                    for runs in edges {
                        assert_eq!(
                            v::v2_moe_secondary_fits(free, pages, total, extent, runs),
                            rt::secondary_fits(free, pages, total, extent, runs),
                            "free={free} pages={pages} total={total} extent={extent} runs={runs}",
                        );
                    }
                }
            }
        }
    }
}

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

        let max_cw = [0u32, 1, 15, 16, 21, 25, 31, 32, 42, 56, 63, 64, pick32(&mut d, 200)][d.below(13)];
        let words_pw = [0u32, 1, 2, 4, 8, 16, 18, 21, 24, 25, 32, pick32(&mut d, 96)][d.below(12)];
        let scw = alike(
            || v::v2_moe_staged_chunk_waves(max_cw, words_pw),
            || rt::staged_chunk_waves(max_cw, words_pw),
        );
        seen.note("staged chunk waves ok", scw.is_some());
        seen.note("staged chunk waves refused", scw.is_none());

        let max_chunk_w = [
            0u32,
            18,
            32,
            64,
            864,
            1024,
            1_073_741_824,
            (pick32(&mut d, 4096) / 32) * 32,
            num(&mut d) as u32,
        ][d.below(9)];
        let chunk_w = [
            0u32,
            1,
            18,
            32,
            432,
            max_chunk_w,
            max_chunk_w.saturating_add(1),
            pick32(&mut d, 2048),
        ][d.below(8)];
        let scb = alike(
            || v::v2_moe_staged_copy_bytes(chunk_w, max_chunk_w),
            || rt::staged_copy_bytes(chunk_w, max_chunk_w),
        );
        seen.note("staged copy bytes ok", scb.is_some());
        seen.note("staged copy bytes refused", scb.is_none());
    }
    seen.each_at_least(500);
}

#[test]
fn automatic_wide_read_matches_rattle_including_each_independent_missing_bit() {
    let masks = [0, 0x7fff, 0x77ff, 0x6fff, 0x3fff, 0x5800, u32::MAX];
    for eligible in [false, true] {
        for rows in [0, 1024, 2048, 4095, 4096, 4097, 8192, u32::MAX] {
            for slot in [0, 32, 63, 64, 65, u32::MAX] {
                for a in masks {
                    for b in masks {
                        alike(
                            || v::v2_moe_auto_wide_read(eligible, rows, slot, a, b),
                            || rt::auto_wide_read(eligible, rows, slot, a, b),
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn narrow_reads_charge_staged_or_chained_bytes_against_the_original_reservation() {
    for n in [0, 512, 1023, 1024, 1025, 4096, u32::MAX] {
        for (a, b) in [(0, 0), (32, 32), (32, 64), (64, 32), (64, 64)] {
            for need in [0u64, 1, 65_536, 2_516_582_400, u64::MAX] {
                for cap in [0, need.saturating_sub(1), need, need.saturating_add(1), u64::MAX] {
                    alike(
                        || v::v2_moe_narrow_fits(n, a, b, need, cap),
                        || rt::narrow_fits(n, a, b, need, cap),
                    );
                }
            }
        }
    }
}

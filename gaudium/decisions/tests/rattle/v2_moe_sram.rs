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
fn exact_w2_correction_groups_match_rattle() {
    let (mut d, mut seen) = (Dice(0x1667), Reached::default());
    let most = i32::MAX as u32;
    for lane in (0..70).chain([127, 128, most, u32::MAX]) {
        let tag = alike(|| v::v2_w2_pair_tag(lane), || rt::w2_pair_tag(lane));
        // The kernel reads the lane back as `!tag` of a negative word.
        assert_eq!(tag.map(|t| (!(t as i32), (t as i32) < 0)), (lane < 64).then_some((lane as i32, true)));
    }
    for _ in 0..60_000 {
        let tiles = [0u32, 1, 2, 28, 32, 8_388_607, 8_388_608, num(&mut d) as u32][d.below(8)];
        let ti = [0u32, tiles.saturating_sub(1), tiles, d.below(40) as u32, num(&mut d) as u32][d.below(5)];
        let (q, lane) = (d.below(6) as u32, [0u32, 63, 64, d.below(64) as u32][d.below(4)]);
        let at = alike(|| v::v2_w2_activation(ti, q, lane, tiles), || rt::w2_activation(ti, q, lane, tiles));
        seen.note("activation", at.is_some());
        seen.note("activation refused", at.is_none());
        assert!(at.is_none_or(|a| a <= most && (a / 256, a / 64 % 4, a % 64) == (ti, q, lane)));

        let count = [0u32, 1, 15, 16, 17, 127, 128, 129, 1542, d.below(400) as u32, num(&mut d) as u32][d.below(11)];
        let rows = [0u32, 15, 16, 17, 127, 128, 129, count, count.saturating_add(1), d.below(140) as u32][d.below(10)];
        let records = [count, count.saturating_add(1), 19_058, most, most + 1, u32::MAX, num(&mut d) as u32][d.below(7)];
        let last = records.saturating_sub(count);
        let start = [0u32, last, last.saturating_add(1), d.below(20_000) as u32, num(&mut d) as u32][d.below(5)];
        let read = alike(|| v::v2_w2_pair_read(start, count, records, rows), || rt::w2_pair_read(start, count, records, rows));
        seen.note("pair", read.is_some());
        seen.note("pair refused", read.is_none());

        // What a pair is given is what the kernel side accepts, and reads as long.
        if let (Some(n), Some(tag)) = (read, v::v2_w2_pair_tag(lane)) {
            assert_eq!(alike(|| v::v2_w2_group_read(start, count, records, tag, n), || rt::w2_group_read(start, count, records, tag, n)), Some(n));
            seen.note("pair read back", true);
        }
        let first = [0u32, 127, 128, most, most + 1, u32::MAX - 64, u32::MAX - 63, u32::MAX, num(&mut d) as u32][d.below(9)];
        let active = [0u32, 1, 2, count, count.saturating_add(1), u32::MAX, d.below(200) as u32][d.below(7)];
        let group = alike(
            || v::v2_w2_group_read(start, count, records, first, active),
            || rt::w2_group_read(start, count, records, first, active),
        );
        seen.note("single group", group.is_some() && first < 128);
        seen.note("pair group", group.is_some() && first >= 128);
        seen.note("group refused", group.is_none());
    }
    seen.each_at_least(500);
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

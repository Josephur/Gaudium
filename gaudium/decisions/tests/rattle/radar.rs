//! `radar`, `insight_taps` and `kv_batch_off`: chunks of a context, where their rows lie, and the range of each slot.
use super::{alike, near, num, or_none, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::radar;

#[test]
fn chunks_rows_and_ranges_are_the_same() {
    let (mut d, mut seen) = (Dice(0x4ada), Reached::default());
    for _ in 0..60_000 {
        let (n, tokens) = (num(&mut d), num(&mut d));
        alike(|| or_none(|| v::rd_chunks_for(n, tokens)), || radar::chunks_for(n, tokens));
        alike(|| v::rd_ready(n, tokens), || radar::whole_parts(n, tokens));
        alike(|| v::rd_per(n, tokens), || radar::whole_parts(n, tokens));
        alike(|| v::rd_lane_cap(n, tokens), || radar::whole_parts(n, tokens));
        alike(|| v::rd_kv_chunk(n, tokens), || radar::kv_chunk_of(n, tokens));
        alike(|| v::rd_cap(n, tokens), || radar::capped(n, tokens));

        // sizes as a load has them, and any
        let real = d.below(3) != 0;
        let tokens = if real { 1 << d.below(13) } else { tokens };
        let context = if real { d.next() >> 44 } else { num(&mut d) };
        let cap = near(&mut d, context / tokens.max(1));
        let (kv_chunk, most) = (tokens.wrapping_mul(1 + d.below(64) as u64).wrapping_add(u64::from(d.below(8) == 0)), near(&mut d, tokens));
        let ok = alike(|| or_none(|| v::rd_chunk_ok(tokens, context, cap, kv_chunk, most)), || radar::chunk_ok(tokens, context, cap, kv_chunk, most));
        seen.answer(["a chunk size taken", "a chunk size refused", "a context past 64 bits"], ok);

        let (a, b, c, e) = (num(&mut d), num(&mut d), num(&mut d), num(&mut d));
        alike(|| or_none(|| v::rd_row0(a, b, c)), || radar::first_row(a, b, c));
        alike(|| or_none(|| v::kv_batch_off(a, b, c, e)), || radar::head_off(a, b, c, e));
        let place = alike(|| or_none(|| v::rd_lane_chunk(a, b, c)), || radar::lane_place(a, b, c));
        seen.note("a place in the table", place.is_some());
        seen.note("a place past 64 bits", place.is_none());

        // a plane around the ends of its handle, and any numbers
        let (held, all) = (num(&mut d), num(&mut d));
        let inside = held.wrapping_add(d.next() % all.max(1));
        let at = if d.below(4) == 0 { a } else { near(&mut d, inside) };
        let left = held.wrapping_add(all).wrapping_sub(at);
        let bytes = match d.below(4) { 0 => b, 1 => d.below(8) as u64, _ => near(&mut d, left) };
        let word = alike(|| v::rd_key_word(held, all, at, bytes), || radar::key_word(held, all, at, bytes));
        if let Some(offset) = word {
            assert!(held + offset == at && bytes >= v::RD_KEY_WORD && offset + bytes <= all);
        }
        seen.note("a key plane inside its handle", word.is_some());
        seen.note("a key plane outside its handle", word.is_none() && bytes >= v::RD_KEY_WORD);
        seen.note("a key plane shorter than a word", word.is_none() && bytes < v::RD_KEY_WORD);

        let small = |d: &mut Dice| 1 + d.below(12) as u64;
        let any = d.below(4) == 0;
        let (kv, width, per_kv) = if any { (a, b, c) } else { (small(&mut d), 4 * small(&mut d) + u64::from(d.below(9) == 0), small(&mut d)) };
        let (most_kv, most_row, most_per) = (near(&mut d, kv), near(&mut d, kv.wrapping_mul(width)), near(&mut d, per_kv));
        let (ordered, known) = (d.below(9) != 0, d.below(9) != 0);
        let taken = alike(
            || v::rd_take(ordered, known, kv, width, per_kv, most_kv, most_row, most_per),
            || radar::takes_attention(ordered, known, kv, width, per_kv, most_kv, most_row, most_per),
        );
        seen.note("an attention shape taken", taken);
        seen.note("an attention shape refused", !taken);

        let hidden = num(&mut d);
        let (file_hidden, layers, layer) = (if d.below(9) == 0 { num(&mut d) } else { hidden }, small(&mut d), d.below(8) as u64);
        let (stride, most) = (if d.below(2) == 0 { hidden.wrapping_mul(2) } else { near(&mut d, hidden.wrapping_mul(2)) }, near(&mut d, hidden));
        let bf16 = d.below(9) != 0;
        let takes = alike(
            || or_none(|| v::it_probes_take(bf16, file_hidden, layer, hidden, layers, stride, most)),
            || radar::takes_hidden(bf16, file_hidden, layer, hidden, layers, stride, most),
        );
        seen.answer(["hidden rows taken", "hidden rows refused", "a limit past 64 bits"], takes);
    }
    seen.each_at_least(200);
}

#[test]
fn retained_planes_fit_in_the_same_bytes() {
    let mut d = Dice(0xf132f07a);
    for _ in 0..20_000 {
        let (n, stride, tail) = (num(&mut d), num(&mut d), num(&mut d));
        let end = n.saturating_mul(stride).saturating_add(tail);
        for free in [0, end.saturating_sub(1), end, end.saturating_add(1), u64::MAX] {
            alike(|| v::rd_plane_extent(n, stride, tail, free), || radar::plane_extent(n, stride, tail, free));
        }
    }
}

#[test]
fn live_key_bytes_matches_rattle() {
    let rows = [0, 1, 128, 1_023, 1_024, 1_025, 8_320, 9_216, 1_048_576, u64::MAX / 512, u64::MAX / 512 + 1, u64::MAX];
    let chunks = [0, 1, 128, 1_024, u64::MAX];
    let widths = [0, 1, 512, u64::MAX];
    for bf16 in [false, true] {
        for groups in [0, 1, 2] {
            for ctx in rows {
                for cap in rows {
                    for chunk in chunks {
                        for row in widths {
                            let got = alike(
                                || v::rd_live_key_bytes(bf16, groups, ctx, cap, chunk, row),
                                || radar::live_key_bytes(bf16, groups, ctx, cap, chunk, row),
                            );
                            if got > 0 {
                                assert!(bf16 && groups == 1 && ctx > 0 && chunk > 0 && row > 0);
                                assert_eq!(got % row, 0);
                                let padded = got / row;
                                assert!(padded >= ctx && padded <= cap && padded % chunk == 0);
                                assert!(cap.checked_mul(row).is_some_and(|lim| got <= lim));
                            }
                        }
                    }
                }
            }
        }
    }

    let (mut d, mut seen) = (Dice(0x1688), Reached::default());
    for _ in 0..60_000 {
        let bf16 = d.below(6) != 0;
        let groups = match d.below(6) {
            0 => 0,
            1 => 2,
            _ => 1,
        };
        let chunk = match d.below(6) {
            0 => 0,
            1 => 1,
            2 => 128,
            3 => 1_024,
            4 => num(&mut d),
            _ => 1_024,
        };
        let row = match d.below(5) {
            0 => 0,
            1 => 1,
            2 => num(&mut d),
            _ => 512,
        };
        let ctx = match d.below(6) {
            0 => 0,
            1 => num(&mut d),
            2 => (1 + d.below(1_024) as u64) * 1_024,
            _ => 1 + (d.next() % 1_048_576),
        };
        let cap = match d.below(6) {
            0 => 0,
            1 => num(&mut d),
            2 => ctx.saturating_sub(1),
            3 => ctx,
            4 => ctx.checked_next_multiple_of(chunk.max(1)).unwrap_or(u64::MAX),
            _ => near(&mut d, ctx.saturating_add(chunk)),
        };
        let got = alike(
            || v::rd_live_key_bytes(bf16, groups, ctx, cap, chunk, row),
            || radar::live_key_bytes(bf16, groups, ctx, cap, chunk, row),
        );
        seen.note("live view aligned", got > 0 && chunk > 0 && ctx % chunk == 0);
        seen.note("live view padded", got > 0 && chunk > 0 && ctx % chunk != 0);
        seen.note("non-bf16 fallback", !bf16 && got == 0);
        seen.note("multi-group fallback", bf16 && groups != 1 && got == 0);
        seen.note("zero geometry fallback", bf16 && groups == 1 && (ctx == 0 || chunk == 0 || row == 0) && got == 0);
        seen.note(
            "padded past capacity fallback",
            bf16 && groups == 1 && ctx > 0 && chunk > 0 && row > 0 && ctx <= cap
                && ctx.checked_next_multiple_of(chunk).is_some_and(|p| p > cap)
                && got == 0,
        );
        seen.note(
            "overflow fallback",
            bf16 && groups == 1 && ctx > 0 && chunk > 0 && row > 0 && ctx <= cap
                && (ctx.checked_next_multiple_of(chunk).is_none() || cap.checked_mul(row).is_none())
                && got == 0,
        );
    }
    seen.each_at_least(500);
}

#[test]
fn key_prefill_end_for_every_flag_combination() {
    for prepared in [false, true] {
        for begun in [false, true] {
            for owner in [false, true] {
                alike(
                    || v::rd_observer_end(prepared, begun, owner),
                    || radar::observer_end(prepared, begun, owner),
                );
            }
        }
    }
}

#[test]
fn radar_key_head_matches_rattle() {
    for q in [0u64, 1, 2, 3, 4, 32, u64::MAX] {
        for k in [0, 1, 2, 3, 4, q, u64::MAX] {
            for h in [0, 1, 2, q.saturating_sub(1), q, u64::MAX] {
                alike(|| v::rd_key_head(h, q, k), || radar::key_head(h, q, k));
            }
        }
    }
}

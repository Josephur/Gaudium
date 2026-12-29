//! Small helpers the model families share: the step-bucket ladder, the soft cap of a logits row and the
//! `/slots` view of the lanes. Attention, recurrence, routing and tensor layout stay with each model.

use crate::core::lanes::LaneTable;
use crate::engine::LaneView;

/// Decode-step bucket (chunks of the global caches a step reads): the smallest rung of the ladder
/// `1, 2, 3, 4, 6, 8, 12, 16, ...` that holds `need` chunks, capped at `max_chunks`.
// TODO(rusty-bends-overhaul): need.clamp(1, max) <= step_bucket(need, max) <= max_chunks.
pub fn step_bucket(need: u64, max_chunks: u64) -> u64 {
    let need = need.clamp(1, max_chunks);
    let mut p = 1u64;
    loop {
        if p >= need {
            return p.min(max_chunks);
        }
        let mid = p + p / 2;
        if p >= 2 && mid >= need {
            return mid.min(max_chunks);
        }
        p *= 2;
    }
}

/// Applies a final-logit soft cap `cap * tanh(x / cap)` in f32 to a row of BF16 bit patterns whose
/// arg-max the card took before the cap, rounding back to BF16 (`cap <= 0`: none). The rounding
/// makes ties of logits that were apart: those that tie with the top but were below it go one
/// BF16 step down, so that a pick from the row is the card's (the lowest index of the highest
/// raw logits).
// TODO(rusty-bends-overhaul): the first arg-max of the row is the same before and after.
pub(crate) fn softcap_bf16_keeping_top(words: &mut [u16], cap: f32) {
    use crate::fp8::bf16_to_f32;
    if cap <= 0.0 {
        return;
    }
    let table = softcap_table(cap);
    let top = words.iter().map(|&w| bf16_to_f32(w)).fold(f32::NEG_INFINITY, f32::max);
    let capped_top = words.iter().map(|&w| bf16_to_f32(table[usize::from(w)])).fold(f32::NEG_INFINITY, f32::max);
    for bits in words {
        let below = bf16_to_f32(*bits) < top;
        *bits = table[usize::from(*bits)];
        if below && bf16_to_f32(*bits) >= capped_top {
            *bits = bf16_below(*bits);
        }
    }
}

/// The next BF16 below a finite one.
fn bf16_below(bits: u16) -> u16 {
    match bits {
        0 | 0x8000 => 0x8001,
        b if b & 0x8000 == 0 => b - 1,
        b => b + 1,
    }
}

/// The soft cap of every BF16 bit pattern, computed once for a cap.
fn softcap_table(cap: f32) -> std::sync::Arc<[u16]> {
    use std::sync::{Arc, Mutex, PoisonError};
    static TABLES: Mutex<Vec<(u32, Arc<[u16]>)>> = Mutex::new(Vec::new());
    let mut tables = TABLES.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((_, table)) = tables.iter().find(|(c, _)| *c == cap.to_bits()) {
        return table.clone();
    }
    let of = |bits: u16| crate::fp8::f32_to_bf16_rne((crate::fp8::bf16_to_f32(bits) / cap).tanh() * cap);
    let table: Arc<[u16]> = (0..=u16::MAX).map(of).collect();
    tables.push((cap.to_bits(), table.clone()));
    table
}

/// The request half of one lane's `/slots` row.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct LaneJobView {
    pub id: u64,
    pub prompt_tokens: u64,
    pub generated: u64,
    pub reused: u64,
}

/// The `/slots` view of `n` lanes: each lane's table state, plus its request (`job(i)`) if any.
pub(crate) fn lane_views(
    table: &LaneTable,
    n: usize,
    mut job: impl FnMut(usize) -> Option<LaneJobView>,
) -> Vec<LaneView> {
    (0..n)
        .map(|i| {
            let base = LaneView {
                state: table.state_name(i),
                busy: table.is_busy(i),
                ..LaneView::default()
            };
            match job(i) {
                Some(j) => LaneView {
                    job: Some(j.id),
                    prompt_tokens: j.prompt_tokens,
                    generated: j.generated,
                    reused: j.reused,
                    ..base
                },
                None => base,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_soft_capped_row_keeps_the_top_the_card_picked() {
        use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
        let first_max = |row: &[u16]| {
            let v: Vec<f32> = row.iter().map(|&b| bf16_to_f32(b)).collect();
            (0..v.len()).fold(0, |m, i| if v[i] > v[m] { i } else { m })
        };
        let capped = |row: &[u16]| row.iter().map(|&b| softcap_table(30.0)[usize::from(b)]).collect::<Vec<u16>>();
        for vals in [[70.0f32, 71.0, 71.0, 3.0], [-0.0, -5.0, 0.0, -1.0], [-90.0, -80.0, -80.5, -95.0], [16.0, 12.0, 16.125, 16.0]] {
            let raw: Vec<u16> = vals.iter().map(|&v| f32_to_bf16_rne(v)).collect();
            let plain = capped(&raw);
            let mut kept = raw.clone();
            softcap_bf16_keeping_top(&mut kept, 30.0);
            let top = first_max(&raw);
            assert_eq!(first_max(&kept), top, "{vals:?}");
            assert_eq!(kept[top], plain[top]);
            // no entry moves by more than the one step
            assert!(kept.iter().zip(&plain).all(|(&k, &p)| k == p || k == bf16_below(p)), "{vals:?}");
        }
        // 70 and 71 cap to the same BF16
        let tied = capped(&[70.0f32, 71.0].map(f32_to_bf16_rne));
        assert_eq!(tied[0], tied[1]);
    }

    #[test]
    fn step_bucket_ladder_is_bounded_and_monotone() {
        for max in [1u64, 2, 3, 5, 8, 33, 64] {
            let mut prev = 0;
            for need in 0..=max + 2 {
                let b = step_bucket(need, max);
                assert!(
                    b >= need.clamp(1, max) && b <= max,
                    "need {need} max {max} -> {b}"
                );
                assert!(b >= prev);
                prev = b;
            }
        }
        assert_eq!(step_bucket(5, 64), 6);
        assert_eq!(step_bucket(9, 64), 12);
        assert_eq!(step_bucket(33, 64), 48);
    }

    #[test]
    fn lane_views_fill_the_request_half_only_for_occupied_lanes() {
        let t = LaneTable::new(3);
        let v = lane_views(&t, 3, |i| {
            (i == 1).then_some(LaneJobView {
                id: 9,
                prompt_tokens: 4,
                generated: 2,
                reused: 1,
            })
        });
        assert_eq!(v.len(), 3);
        let free = LaneView {
            state: t.state_name(0),
            busy: t.is_busy(0),
            ..LaneView::default()
        };
        assert_eq!(v[0], free);
        assert_eq!(v[1].job, Some(9));
        assert_eq!((v[1].prompt_tokens, v[1].generated, v[1].reused), (4, 2, 1));
        assert_eq!(v[1].state, t.state_name(1));
    }
}

//! SRAM banks that experts of different sizes share.
//!
//! The graph checker requires each new write to cover all previous views.
//! Reserve a fixed capacity per bank. Each expert occupies a pitched slot.
//! The launch grid writes only its K live rows and the GEMM sees only those rows.
use g2cf_exec::arena::Span;

// TODO(rusty-bends-overhaul): both pitches divide the same capacity and neither bank extends outside its original slot.
pub(super) fn shared_banks(
    arena: Span,
    mut banks: [Span; 2],
    columns: [u32; 2],
    count: u32,
    need: u64,
) -> Result<[Span; 2], String> {
    fn multiple(a: u64, b: u64) -> Result<u64, String> {
        let (mut x, mut y) = (a, b);
        while y != 0 {
            (x, y) = (y, x % y);
        }
        a.checked_div(x)
            .and_then(|d| d.checked_mul(b))
            .filter(|&v| v != 0)
            .ok_or_else(|| "invalid shared bank alignment".into())
    }
    let mut unit = 1024; // one LBF16 row
    for n in columns {
        unit = multiple(
            unit,
            (2 * u64::from(n))
                .checked_mul(u64::from(count))
                .ok_or("expert pitch overflow")?,
        )?;
    }
    if banks[0].overlaps(banks[1]) {
        return Err("overlapping joined banks".into());
    }
    for b in &mut banks {
        let bytes = b.bytes() / unit * unit;
        if !arena.contains(*b) || bytes < need {
            return Err("joined expert exceeds unpack bank".into());
        }
        *b = b.subspan(0, bytes).map_err(|e| e.to_string())?;
    }
    Ok(banks)
}

// TODO(rusty-bends-overhaul): every matrix has K contiguous rows before the next slot starts.
pub(super) fn pitch(bank: Span, n: u32, k: u32, count: u32) -> Result<u32, String> {
    let stride = (2 * u64::from(n))
        .checked_mul(u64::from(count))
        .ok_or("invalid expert stride")?;
    bank.bytes()
        .checked_div(stride)
        .filter(|&rows| rows >= u64::from(k) && rows * stride == bank.bytes())
        .and_then(|rows| u32::try_from(rows).ok())
        .ok_or_else(|| "invalid expert bank pitch".into())
}

#[test]
fn shared_planes_fit_both_expert_orders() {
    let arena = g2cf_exec::arena::Arena::sram(g2cf_exec::arena::SRAM_BYTES).unwrap().backing();
    let pair = [
        arena.subspan(0, 24 << 20).unwrap(),
        arena.subspan(24 << 20, 22 << 20).unwrap(),
    ];
    for (n, k, q, count) in [(4096, 768, 1, 2), (4096, 768, 1, 3), (7168, 1536, 2, 2)] {
        let bytes = u64::from(n / q * k * 2 * count);
        let both = shared_banks(arena, pair, [n / q, k / q], count, bytes).unwrap();
        for b in both {
            assert!(pitch(b, n / q, k, count).unwrap() >= k);
            assert!(pitch(b, k / q, n, count).unwrap() >= n);
            assert!(b.bytes().is_multiple_of(1024));
        }
    }
    assert!(shared_banks(arena, [pair[0]; 2], [128; 2], 2, 4096).is_err());
    assert!(shared_banks(arena, pair, [128; 2], 2, 24 << 20).is_err());
    assert!(pitch(pair[0], 4096, 4096, 2).is_err());
    assert!(pitch(pair[0], 0, 4, 1).is_err());
}

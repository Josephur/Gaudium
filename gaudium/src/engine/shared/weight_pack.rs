//! Host packing of contiguous checkpoint matrices for K-by-N weight banks.

/// `count` matrices, one behind the other, of `k` x `n` values of `code` bytes (FP8 or BF16).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bank {
    pub k: usize,
    pub n: usize,
    pub count: usize,
    pub code: usize,
}

impl Bank {
    pub(crate) fn bytes(self) -> Option<usize> {
        self.k.checked_mul(self.n)?.checked_mul(self.code)?.checked_mul(self.count)
    }

    /// Fills `out`, whole K rows of the bank from byte `at` on.
    // TODO(rusty-bends-overhaul): value (n, k) of matrix e moves to (k, n) of the same matrix, once
    // over all pieces.
    pub(crate) fn rows(self, src: &[u8], at: usize, mut out: &mut [u8]) {
        let (row, size) = (self.n * self.code, self.n * self.code * self.k);
        let mut at = at;
        while !out.is_empty() {
            let (e, k0) = (at / size, at % size / row);
            let bytes = (size - k0 * row).min(out.len());
            let (part, rest) = std::mem::take(&mut out).split_at_mut(bytes);
            let src = &src[e * size..][..size];
            if self.code == 1 {
                transpose(src, part, self.k, self.n, k0);
            } else {
                transpose(src.as_chunks::<2>().0, part.as_chunks_mut::<2>().0, self.k, self.n, k0);
            }
            (at, out) = (at + bytes, rest);
        }
    }
}

/// Transpose one complete BF16 matrix from N rows of K into K rows of N.
/// The caller provides exactly `n * k * 2` bytes for the validated shape.
pub(in crate::engine) fn transpose_bf16(src: &[u8], n: usize, k: usize) -> Vec<u8> {
    debug_assert_eq!(src.len(), n * k * 2);
    let mut out = vec![0; src.len()];
    Bank { k, n, count: 1, code: 2 }.rows(src, 0, &mut out);
    out
}

/// Writes the K rows from `k0` on that `out` holds. Eight source rows at a time, so a store writes
/// eight neighbours, and a block of K rows at a time, which the second-level cache holds.
fn transpose<T: Copy>(src: &[T], out: &mut [T], k: usize, n: usize, k0: usize) {
    const LANES: usize = 8;
    const BLOCK: usize = 128;
    for (b, out) in out.chunks_mut(BLOCK * n).enumerate() {
        let (first, len) = (k0 + b * BLOCK, out.len() / n);
        for (g, group) in src.chunks(LANES * k).enumerate() {
            if group.len() == LANES * k {
                let rows: [&[T]; LANES] = std::array::from_fn(|i| &group[i * k + first..][..len]);
                for (j, out) in out.chunks_exact_mut(n).enumerate() {
                    let values: [T; LANES] = std::array::from_fn(|i| rows[i][j]);
                    out[g * LANES..][..LANES].copy_from_slice(&values);
                }
            } else {
                for (i, row) in group.chunks_exact(k).enumerate() {
                    for (out, &v) in out.chunks_exact_mut(n).zip(&row[first..][..len]) {
                        out[g * LANES + i] = v;
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whole_bf16_transpose_preserves_every_byte_in_partial_blocks() {
        let special = [0x0000u16, 0x8000, 0x0001, 0x807f, 0x7f80, 0xff80, 0x7f81, 0xffc1];
        for (n, k) in [(3, 2), (9, 131), (17, 129), (1, 5), (0, 3), (3, 0)] {
            let src: Vec<[u8; 2]> = (0..n * k)
                .map(|i| special.get(i % 113).copied().unwrap_or(i as u16).to_le_bytes())
                .collect();
            let mut expected = Vec::with_capacity(src.len() * 2);
            for column in 0..k {
                for row in 0..n {
                    expected.extend_from_slice(&src[row * k + column]);
                }
            }
            assert_eq!(transpose_bf16(src.as_flattened(), n, k), expected, "{n} x {k}");
        }
    }

    #[test]
    fn every_value_moves_once_whatever_the_pieces() {
        for (k, n, count) in [(2048, 1024, 3), (512, 2048, 2), (7, 130, 40), (65, 64, 1), (64, 1, 1), (8192, 4, 1), (7, 13, 2), (19, 31, 1), (8, 24_832, 1)] {
            for code in [1, 2] {
                let bank = Bank { k, n, count, code };
                let src: Vec<u8> = (0..bank.bytes().unwrap()).map(|i| ((i * 31) ^ (i / 239)) as u8).collect();
                let mut want = vec![0u8; src.len()];
                for (e, (s, w)) in src.chunks_exact(k * n * code).zip(want.chunks_exact_mut(k * n * code)).enumerate() {
                    assert!(e < count);
                    for (i, v) in s.chunks_exact(code).enumerate() {
                        w[(i % k * n + i / k) * code..][..code].copy_from_slice(v);
                    }
                }
                for rows in [1, 3, 200, k * count] {
                    let mut out = vec![0u8; src.len()];
                    let piece = rows * n * code;
                    if src.len() / piece > 4096 {
                        continue;
                    }
                    out.chunks_mut(piece).enumerate().for_each(|(i, out)| bank.rows(&src, i * piece, out));
                    assert!(out == want, "{bank:?} by {rows}");
                }
            }
        }
    }
}

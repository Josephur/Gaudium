//! Safe Rust border for character-class lookup and pre-tokenization piece splitting in
//! `gaudium/rattle/rt/src/tokenizer/char_classes.rt`.
use std::mem::MaybeUninit;

const PRETOK_OK: u8 = 0;

/// Pre-tokenization regex state-machine variant.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PretokMode {
    Qwen2 = 0,
    Qwen35 = 1,
    LetterCase = 2,
    TekkenV15 = 3,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PretokResult {
    status: u8,
    n_pieces: usize,
    n_chars: usize,
}

extern "C" {
    fn gr_char_class(cp: u32, runs: *const u32, runs_len: usize) -> u8;
    #[allow(clippy::too_many_arguments)]
    fn gr_pretok_split(
        text: *const u8,
        text_len: usize,
        runs: *const u32,
        runs_len: usize,
        mode: u8,
        chars: *mut u32,
        chars_len: usize,
        offs: *mut usize,
        offs_len: usize,
        cls: *mut u8,
        cls_len: usize,
        ends: *mut usize,
        ends_len: usize,
        res: *mut PretokResult,
    );
}

/// Character class ID (`0..=6`) of Unicode scalar `cp` from `runs` (`CLASS_RUNS`).
#[inline]
pub fn char_class(cp: u32, runs: &[u32]) -> u8 {
    // SAFETY: `gr_char_class` reads only within `runs[..runs.len()]`.
    unsafe { gr_char_class(cp, runs.as_ptr(), runs.len()) }
}

/// Splits valid UTF-8 `text` into pre-tokenizer pieces, returning ascending piece end byte offsets
/// (`ends.last() == Some(&text.len())` when non-empty).
// TODO(rusty-bends-overhaul): for any UTF-8 text of `n` bytes, `n_chars <= n` and `n_pieces <= n`,
// so buffers of length `n` (`n + 1` for `offs`) always hold every piece on the first pass.
pub fn pretok_split(text: &str, runs: &[u32], mode: PretokMode) -> Vec<usize> {
    let b = text.as_bytes();
    let n = b.len();
    if n == 0 {
        return Vec::new();
    }
    const SMALL: usize = 256;
    let mut ends: Vec<usize> = Vec::with_capacity(n);
    let mut res = MaybeUninit::<PretokResult>::uninit();

    let r = if n <= SMALL {
        let mut chars = [const { MaybeUninit::<u32>::uninit() }; SMALL];
        let mut offs = [const { MaybeUninit::<usize>::uninit() }; SMALL + 1];
        let mut cls = [const { MaybeUninit::<u8>::uninit() }; SMALL];
        // SAFETY: `n <= SMALL`, so every scratch buffer has room for all `n_chars <= n` entries,
        // and `ends` has capacity `n >= n_pieces`.
        unsafe {
            gr_pretok_split(
                b.as_ptr(),
                n,
                runs.as_ptr(),
                runs.len(),
                mode as u8,
                chars.as_mut_ptr().cast(),
                n,
                offs.as_mut_ptr().cast(),
                n + 1,
                cls.as_mut_ptr().cast(),
                n,
                ends.as_mut_ptr(),
                n,
                res.as_mut_ptr(),
            );
            res.assume_init()
        }
    } else {
        let mut chars: Vec<u32> = Vec::with_capacity(n);
        let mut offs: Vec<usize> = Vec::with_capacity(n + 1);
        let mut cls: Vec<u8> = Vec::with_capacity(n);
        // SAFETY: every scratch buffer has capacity `n` (`n + 1` for `offs`), and `ends` has
        // capacity `n >= n_pieces`.
        unsafe {
            gr_pretok_split(
                b.as_ptr(),
                n,
                runs.as_ptr(),
                runs.len(),
                mode as u8,
                chars.as_mut_ptr(),
                n,
                offs.as_mut_ptr(),
                n + 1,
                cls.as_mut_ptr(),
                n,
                ends.as_mut_ptr(),
                n,
                res.as_mut_ptr(),
            );
            res.assume_init()
        }
    };
    assert_eq!(r.status, PRETOK_OK, "gr_pretok_split failed with status {}", r.status);
    assert!(r.n_pieces <= n, "gr_pretok_split piece count exceeded input length");
    // SAFETY: `gr_pretok_split` wrote `r.n_pieces` valid byte offsets into `ends[..r.n_pieces]`.
    unsafe { ends.set_len(r.n_pieces) };
    ends
}

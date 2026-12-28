//! Safe Rust border for tiktoken rank-table line parsing in
//! `gaudium/rattle/rt/src/tokenizer/tiktoken.rt`.
use std::mem::MaybeUninit;

const TIKTOKEN_OK: u8 = 0;
const TIKTOKEN_NEED_ROOM: u8 = 1;
const TIKTOKEN_BAD_LINE: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiktokenEntry {
    pub offset: usize,
    pub len: usize,
    pub rank: i32,
    pub lineno: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TiktokenParseResult {
    status: u8,
    n_entries: usize,
    n_arena: usize,
    err_lineno: usize,
    err_line_start: usize,
    err_line_len: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TiktokenParseError {
    pub lineno: usize,
    pub line_start: usize,
    pub line_len: usize,
}

pub struct ParsedTiktokenLines {
    pub entries: Vec<TiktokenEntry>,
    pub arena: Vec<u8>,
}

extern "C" {
    fn gr_tiktoken_parse_lines(
        text: *const u8,
        text_len: usize,
        entries: *mut TiktokenEntry,
        entries_len: usize,
        arena: *mut u8,
        arena_len: usize,
        res: *mut TiktokenParseResult,
    );
}

/// Parses every non-empty `<base64> <rank>` line of `text` into decoded token bytes and ranks.
// TODO(rusty-bends-overhaul): every returned entry slice `arena[offset..offset + len]` is within
// `arena.len()`, non-empty, and has `rank >= 0`.
pub fn parse_lines(text: &str) -> Result<ParsedTiktokenLines, TiktokenParseError> {
    let b = text.as_bytes();
    // Minimum single-byte tiktoken line (`AA== 0\n`) is 7 bytes; allocate enough to fit in 1 pass.
    let mut entry_cap = (b.len() / 6).max(64);
    let mut arena_cap = (b.len() / 2).max(256);

    for _ in 0..3 {
        let mut entries: Vec<TiktokenEntry> = Vec::with_capacity(entry_cap);
        let mut arena: Vec<u8> = Vec::with_capacity(arena_cap);
        let mut res = MaybeUninit::<TiktokenParseResult>::uninit();
        // SAFETY: capacities match passed lengths; `gr_tiktoken_parse_lines` writes only in bounds.
        let r = unsafe {
            gr_tiktoken_parse_lines(
                b.as_ptr(),
                b.len(),
                entries.as_mut_ptr(),
                entry_cap,
                arena.as_mut_ptr(),
                arena_cap,
                res.as_mut_ptr(),
            );
            res.assume_init()
        };
        match r.status {
            TIKTOKEN_OK => {
                assert!(r.n_entries <= entry_cap && r.n_arena <= arena_cap);
                // SAFETY: `gr_tiktoken_parse_lines` initialized `n_entries` and `n_arena` bytes.
                unsafe {
                    entries.set_len(r.n_entries);
                    arena.set_len(r.n_arena);
                }
                return Ok(ParsedTiktokenLines { entries, arena });
            }
            TIKTOKEN_NEED_ROOM => {
                entry_cap = entry_cap.max(r.n_entries);
                arena_cap = arena_cap.max(r.n_arena);
            }
            TIKTOKEN_BAD_LINE => {
                assert!(r.err_line_start.saturating_add(r.err_line_len) <= b.len());
                return Err(TiktokenParseError {
                    lineno: r.err_lineno,
                    line_start: r.err_line_start,
                    line_len: r.err_line_len,
                });
            }
            other => panic!("unexpected gr_tiktoken_parse_lines status {other}"),
        }
    }
    panic!("gr_tiktoken_parse_lines did not converge after buffer resize")
}

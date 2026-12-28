//! Safe Rust border for Tekken v15 JSON section scanning, JSON-base64 decoding, and streaming
//! vocab parsing in `gaudium/rattle/rt/src/tokenizer/tekken.rt`.
use std::mem::MaybeUninit;

const TEKKEN_OK: u8 = 0;
const TEKKEN_NEED_ROOM: u8 = 1;
const TEKKEN_ERR: u8 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub len: usize,
    pub present: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TekkenSections {
    pub config: Span,
    pub vocab: Span,
    pub special_tokens: Span,
    pub image: Span,
    pub model_settings_builder: Span,
    pub err_code: u8,
    pub err_at: usize,
    pub err_key_start: usize,
    pub err_key_len: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TekkenVocabEntry {
    pub offset: usize,
    pub len: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TekkenVocabResult {
    status: u8,
    n_entries: usize,
    n_arena: usize,
    err_code: u8,
    err_idx: usize,
    err_at: usize,
    err_got: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TekkenVocabError {
    pub code: u8,
    pub idx: usize,
    pub at: usize,
    pub got: usize,
}

pub struct ParsedTekkenVocab {
    pub entries: Vec<TekkenVocabEntry>,
    pub arena: Vec<u8>,
}

extern "C" {
    fn gr_tekken_split_sections(b: *const u8, b_len: usize, out: *mut TekkenSections);
    fn gr_tekken_decode_b64(raw: *const u8, raw_len: usize, out: *mut u8, out_len: usize) -> isize;
    fn gr_tekken_parse_vocab(
        b: *const u8,
        b_len: usize,
        inner_vocab_size: usize,
        entries: *mut TekkenVocabEntry,
        entries_len: usize,
        arena: *mut u8,
        arena_len: usize,
        res: *mut TekkenVocabResult,
    );
}

/// Scans top-level JSON sections of `tekken.json`.
// TODO(rusty-bends-overhaul): every present `Span` has `start + len <= text.len()` and falls on
// UTF-8 boundaries because quotes, colons, braces, brackets, and commas are ASCII.
pub fn split_sections(text: &str) -> TekkenSections {
    let b = text.as_bytes();
    let mut out = MaybeUninit::<TekkenSections>::uninit();
    // SAFETY: `gr_tekken_split_sections` reads only `b[..b.len()]` and initializes all of `out`.
    let s = unsafe {
        gr_tekken_split_sections(b.as_ptr(), b.len(), out.as_mut_ptr());
        out.assume_init()
    };
    for sp in [s.config, s.vocab, s.special_tokens, s.image, s.model_settings_builder] {
        if sp.present != 0 {
            assert!(sp.start.saturating_add(sp.len) <= b.len(), "section span out of bounds");
        }
    }
    s
}

/// Decodes a JSON-encoded base64 string (unescaping `\/` / `\x`) into raw bytes.
// TODO(rusty-bends-overhaul): decoded byte length is at most `raw.len() / 4 * 3 + 3`.
pub fn decode_b64(raw: &str) -> Option<Vec<u8>> {
    let b = raw.as_bytes();
    let room = b.len() / 4 * 3 + 3;
    let mut out = Vec::with_capacity(room);
    // SAFETY: `gr_tekken_decode_b64` reads `b` and writes at most `room` bytes.
    let n = unsafe { gr_tekken_decode_b64(b.as_ptr(), b.len(), out.as_mut_ptr(), room) };
    let n = usize::try_from(n).ok()?;
    assert!(n <= room, "gr_tekken_decode_b64 exceeded output capacity");
    unsafe { out.set_len(n) };
    Some(out)
}

/// Streams the `vocab` JSON array of `tekken.json` into decoded byte spans up to
/// `inner_vocab_size` entries.
// TODO(rusty-bends-overhaul): every returned entry satisfies `offset + len <= arena.len()` and
// the first 256 entries are verified single bytes `0x00..=0xFF`.
pub fn parse_vocab(
    vocab_slice: &str,
    inner_vocab_size: usize,
) -> Result<ParsedTekkenVocab, TekkenVocabError> {
    let b = vocab_slice.as_bytes();
    let mut entry_cap = inner_vocab_size;
    let mut arena_cap = inner_vocab_size.saturating_mul(8).min(b.len()).max(256);

    for _ in 0..3 {
        let mut entries: Vec<TekkenVocabEntry> = Vec::with_capacity(entry_cap);
        let mut arena: Vec<u8> = Vec::with_capacity(arena_cap);
        let mut res = MaybeUninit::<TekkenVocabResult>::uninit();
        // SAFETY: capacities match passed lengths; `gr_tekken_parse_vocab` writes only in bounds.
        let r = unsafe {
            gr_tekken_parse_vocab(
                b.as_ptr(),
                b.len(),
                inner_vocab_size,
                entries.as_mut_ptr(),
                entry_cap,
                arena.as_mut_ptr(),
                arena_cap,
                res.as_mut_ptr(),
            );
            res.assume_init()
        };
        match r.status {
            TEKKEN_OK => {
                assert!(r.n_entries <= entry_cap && r.n_arena <= arena_cap);
                // SAFETY: `gr_tekken_parse_vocab` initialized `n_entries` and `n_arena` bytes.
                unsafe {
                    entries.set_len(r.n_entries);
                    arena.set_len(r.n_arena);
                }
                return Ok(ParsedTekkenVocab { entries, arena });
            }
            TEKKEN_NEED_ROOM => {
                entry_cap = entry_cap.max(r.n_entries);
                arena_cap = arena_cap.max(r.n_arena);
            }
            TEKKEN_ERR => {
                return Err(TekkenVocabError {
                    code: r.err_code,
                    idx: r.err_idx,
                    at: r.err_at,
                    got: r.err_got,
                });
            }
            other => panic!("unexpected gr_tekken_parse_vocab status {other}"),
        }
    }
    panic!("gr_tekken_parse_vocab did not converge after buffer resize")
}

/// Formats a section-scanner error matching `tekken.rs::split_top_level_sections`.
pub fn format_section_error(text: &str, s: &TekkenSections) -> String {
    let key = text
        .as_bytes()
        .get(s.err_key_start..s.err_key_start.saturating_add(s.err_key_len))
        .and_then(|b| std::str::from_utf8(b).ok())
        .unwrap_or("");
    let at = s.err_at;
    match s.err_code {
        1 => "tekken.json: expected top-level JSON object".into(),
        2 => format!("tekken.json: expected key at byte {at}"),
        3 => format!("tekken.json: expected ':' after '{key}' at byte {at}"),
        4 => format!("tekken.json: expected ',' or '}}' at byte {at}"),
        5 => format!("tekken.json: expected string at byte {at}"),
        6 => format!("tekken.json: unterminated string at byte {at}"),
        7 => format!("tekken.json: unexpected EOF at byte {at}"),
        8 => format!("tekken.json: unterminated container at byte {at}"),
        9 => format!("tekken.json: invalid token at byte {at}"),
        other => format!("tekken.json: error {other} at byte {at}"),
    }
}

/// Formats a vocab-stream error matching `tekken.rs::parse_tekken_vocab`.
pub fn format_vocab_error(e: TekkenVocabError, inner_vocab_size: usize) -> String {
    let (idx, at, got) = (e.idx, e.at, e.got);
    match e.code {
        5 => format!("tekken.json: expected string at byte {at}"),
        6 => format!("tekken.json: unterminated string at byte {at}"),
        7 => format!("tekken.json: unexpected EOF at byte {at}"),
        8 => format!("tekken.json: unterminated container at byte {at}"),
        9 => format!("tekken.json: invalid token at byte {at}"),
        10 => "tekken.json: 'vocab' is not a JSON array".into(),
        11 => format!("tekken.json: vocab[{idx}] is not an object"),
        12 => format!("tekken.json: vocab[{idx}] expected key at byte {at}"),
        13 => format!("tekken.json: vocab[{idx}] expected ':'"),
        14 => format!("tekken.json: vocab[{idx}] invalid rank"),
        15 => format!("tekken.json: vocab[{idx}] invalid base64 token_bytes"),
        16 => format!("tekken.json: vocab[{idx}] expected ',' or '}}'"),
        17 => format!("tekken.json: vocab[{idx}] missing rank"),
        18 => format!("tekken.json: vocab[{idx}] has rank {got} (expected {idx})"),
        19 => format!("tekken.json: vocab[{idx}] missing token_bytes"),
        20 => format!("tekken.json: vocab[{idx}] must be single byte 0x{idx:02X}"),
        21 => format!("tekken.json: expected ',' or ']' after vocab[{idx}]"),
        22 => format!("tekken.json: vocab has {got} entries, need {inner_vocab_size}"),
        other => format!("tekken.json: vocab error {other} at entry {idx}"),
    }
}

//! Zero-dependency BPE tokenizer and streaming UTF-8 decoder.
//!
//! Loads Hugging Face `tokenizer.json` files for both:
//! - **ByteLevel BPE** (Qwen2 / Qwen3 / Qwen3.5 / Qwen3.8): GPT-2 byte-to-Unicode alphabet,
//!   exact hand-written Qwen2 / Qwen3.5 pre-tokenizer state machine, and O(n log n) min-heap BPE.
//! - **Character-level `byte_fallback` BPE** (Gemma 4): U+2581 space substitution, `<0xNN>`
//!   byte fallback tokens, and valid-UTF-8 byte-run coalescing on decode.
//! - **ByteLevel BPE with the letter-case pattern** (Inkling 2): a pre-tokenizer that splits
//!   words at case runs (an uppercase run may lead a lowercase one), numbers in groups of three,
//!   punctuation runs with their trailing newlines or slashes, and whitespace runs; its character
//!   classes come from a table generated from the reference tokenizer itself
//!   (`tokenizer/char_classes.rs`). With `ignore_merges` a piece that is a whole vocabulary entry
//!   is that entry, without merging.
//! - **tiktoken rank tables** (Qwen4 `tiktoken.model`, `tokenizer/tiktoken.rs`): byte-level BPE
//!   whose merges follow the rank of the joined bytes, with the special tokens of
//!   `tokenizer_config.json`.
//!
//! [`Tokenizer::encode_segment`] encodes one chat-protocol segment: protocol delimiters with
//! special tokens recognized, message data without (so data never injects a control token).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::path::Path;
use std::sync::Mutex;

use crate::json::{parse_json, JsonValue};

mod char_classes;
mod nfc;
mod nfc_tables;
pub mod gguf;
pub mod tekken;
pub mod tiktoken;

#[derive(Debug)]
pub enum TokenizerError {
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "tokenizer I/O error: {e}"),
            Self::Format(s) => write!(f, "tokenizer format error: {s}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

#[derive(Debug, Clone)]
pub struct AddedToken {
    pub id: i32,
    pub content: String,
    pub special: bool,
}

/// ByteLevel GPT-2 `bytes_to_unicode` lookup tables.
fn byte_level_tables() -> ([u32; 256], HashMap<u32, u8>) {
    let mut b2cp = [0u32; 256];
    let mut cp2b = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for (b, slot) in b2cp.iter_mut().enumerate() {
        let keep =
            (0x21..=0x7E).contains(&b) || (0xA1..=0xAC).contains(&b) || (0xAE..=0xFF).contains(&b);
        let cp = if keep {
            b as u32
        } else {
            let v = 256 + extra;
            extra += 1;
            v
        };
        *slot = cp;
        cp2b.insert(cp, b as u8);
    }
    (b2cp, cp2b)
}

#[inline]
fn pair_key(a: i32, b: i32) -> u64 {
    ((a as u32 as u64) << 32) | (b as u32 as u64)
}

const FLAG_L: u8 = 1;
const FLAG_M: u8 = 2;
const FLAG_N: u8 = 4;
const FLAG_WS: u8 = 8;

/// A character's classes under the Qwen patterns (`\p{L}`, `\p{M}`, `\p{N}`, `\s`), as the
/// reference library's regular-expression engine sees them: the generated `char_classes.rs`
/// table (the same classes the letter-case pattern reads).
#[inline]
fn char_flags(c: char) -> u8 {
    match char_class(c) {
        CharClass::Upper | CharClass::Lower | CharClass::Both => FLAG_L,
        CharClass::Mark => FLAG_M,
        CharClass::Number => FLAG_N,
        CharClass::Space => FLAG_WS,
        CharClass::Other => 0,
    }
}

/// Exact Qwen2 / Qwen3.5 regex pre-tokenizer state machine over Unicode code points.
/// Returns the end char-index `e > i` of the next isolated piece.
fn match_pretok_at(chars: &[char], i: usize, include_marks: bool) -> usize {
    let n = chars.len();
    let fl = |k: usize| -> u8 {
        if k < n {
            char_flags(chars[k])
        } else {
            0
        }
    };
    let lower_ascii = |k: usize| -> u32 {
        if k >= n {
            return 0;
        }
        let u = chars[k] as u32;
        if (b'A' as u32..=b'Z' as u32).contains(&u) {
            u + 32
        } else if u == 0x017F {
            b's' as u32
        } else {
            u
        }
    };

    // 1. Contractions: (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if chars[i] == '\'' && i + 1 < n {
        let a = lower_ascii(i + 1);
        if a == b's' as u32 || a == b't' as u32 || a == b'm' as u32 || a == b'd' as u32 {
            return i + 2;
        }
        let b = lower_ascii(i + 2);
        if (a == b'r' as u32 && b == b'e' as u32)
            || (a == b'v' as u32 && b == b'e' as u32)
            || (a == b'l' as u32 && b == b'l' as u32)
        {
            return i + 3;
        }
    }

    let f0 = fl(i);
    let lm = if include_marks {
        FLAG_L | FLAG_M
    } else {
        FLAG_L
    };
    let lm_run = |mut k: usize| -> usize {
        while k < n && (fl(k) & lm) != 0 {
            k += 1;
        }
        k
    };

    // 2. [^\r\n\p{L}\p{N}]?[\p{L}(\p{M})]+
    if (f0 & FLAG_L) != 0 {
        return lm_run(i);
    }
    if chars[i] != '\r' && chars[i] != '\n' && (f0 & FLAG_N) == 0 {
        if (fl(i + 1) & lm) != 0 {
            return lm_run(i + 1);
        }
        if (f0 & lm) != 0 {
            return lm_run(i);
        }
    }

    // 3. \p{N} (single digit per piece)
    if (f0 & FLAG_N) != 0 {
        return i + 1;
    }

    // 4.  ?[^\s\p{L}(\p{M})\p{N}]+[\r\n]*
    let is_other = |k: usize| -> bool { k < n && (fl(k) & (FLAG_WS | lm | FLAG_N)) == 0 };
    {
        let mut k = i;
        if chars[k] == ' ' && is_other(k + 1) {
            k += 1;
        }
        if is_other(k) {
            while is_other(k) {
                k += 1;
            }
            while k < n && (chars[k] == '\r' || chars[k] == '\n') {
                k += 1;
            }
            return k;
        }
    }

    // 5-7. Whitespace runs
    if (f0 & FLAG_WS) != 0 {
        let mut j = i;
        while j < n && (fl(j) & FLAG_WS) != 0 {
            j += 1;
        }
        // \s*[\r\n]+
        for k in (i + 1..=j).rev() {
            if chars[k - 1] == '\r' || chars[k - 1] == '\n' {
                return k;
            }
        }
        // \s+(?!\S)
        if j == n {
            return j;
        }
        if j - 1 > i {
            return j - 1;
        }
        // \s+
        return j;
    }

    i + 1
}

/// The `Split` pattern of the letter-case pre-tokenizer, exactly as `tokenizer.json` writes it.
pub const LETTER_CASE_PATTERN: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// A character's class under the letter-case pattern (the ids of `char_classes.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharClass {
    /// Not a space, a letter, a mark or a number (punctuation, symbols, unassigned).
    Other,
    /// `Lu`, `Lt`: may only lead a word's uppercase run.
    Upper,
    /// `Ll`: lowercase only.
    Lower,
    /// `Lm`, `Lo`: a letter of both runs.
    Both,
    /// `M`: in both runs, but not a letter.
    Mark,
    /// `N`.
    Number,
    /// `\s`.
    Space,
}

fn char_class(c: char) -> CharClass {
    let key = ((c as u32) << 3) | 7;
    let runs = &char_classes::CLASS_RUNS;
    // the last run starting at or before `c`
    let k = runs.partition_point(|&r| r <= key);
    match runs[k.saturating_sub(1)] & 7 {
        1 => CharClass::Upper,
        2 => CharClass::Lower,
        3 => CharClass::Both,
        4 => CharClass::Mark,
        5 => CharClass::Number,
        6 => CharClass::Space,
        _ => CharClass::Other,
    }
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at `i`: its end, or `i` when there is none.
fn contraction_end(chars: &[char], i: usize) -> usize {
    if chars.get(i) != Some(&'\'') {
        return i;
    }
    let fold = |k: usize| -> char {
        match chars.get(k) {
            // the one non-ASCII letter that case-folds onto these: U+017F LATIN SMALL LETTER LONG S
            Some('\u{17F}') => 's',
            Some(c) => c.to_ascii_lowercase(),
            None => '\0',
        }
    };
    match (fold(i + 1), fold(i + 2)) {
        ('s' | 't' | 'm' | 'd', _) => i + 2,
        ('r' | 'v', 'e') | ('l', 'l') => i + 3,
        _ => i,
    }
}

/// The letter-case pattern at `i`: the end `e > i` of the next isolated piece. The alternatives
/// are tried in the pattern's order with its backtracking, so the first one that matches wins.
///
/// - `allow_contractions`: attaches trailing `(?i:'s|'t|'re|'ve|'m|'ll|'d)` to word runs (Inkling 2).
/// - `right_align_digits`: groups digit runs right-aligned in threes, `\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`
///   (Tekken v15), rather than left-aligned `\p{N}{1,3}`.
fn match_letter_case_core(
    chars: &[char],
    cls: &[CharClass],
    i: usize,
    allow_contractions: bool,
    right_align_digits: bool,
) -> usize {
    use CharClass::*;
    let n = chars.len();
    let at = |k: usize| if k < n { Some(cls[k]) } else { None };
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    let upper = |k: usize| matches!(at(k), Some(Upper | Both | Mark));
    let lower = |k: usize| matches!(at(k), Some(Lower | Both | Mark));
    // [^\r\n\p{L}\p{N}]
    let prefix = |k: usize| {
        k < n
            && !matches!(cls[k], Upper | Lower | Both | Number)
            && !matches!(chars[k], '\r' | '\n')
    };
    // [^\s\p{L}\p{N}]
    let other = |k: usize| matches!(at(k), Some(Other | Mark));
    let run = |mut k: usize, f: &dyn Fn(usize) -> bool| {
        while f(k) {
            k += 1;
        }
        k
    };
    let finish_word = |end: usize| {
        if allow_contractions {
            contraction_end(chars, end)
        } else {
            end
        }
    };
    // 1. P? U* L+ C?
    for take in [true, false] {
        if take && !prefix(i) {
            continue;
        }
        let k0 = i + usize::from(take);
        let u_end = run(k0, &upper);
        // L+ starts at the last position the U* run can give back to it
        let mut p = u_end;
        loop {
            if lower(p) {
                return finish_word(run(p, &lower));
            }
            if p == k0 {
                break;
            }
            p -= 1;
        }
    }
    // 2. P? U+ L* C?
    for take in [true, false] {
        if take && !prefix(i) {
            continue;
        }
        let k0 = i + usize::from(take);
        let u_end = run(k0, &upper);
        if u_end > k0 {
            return finish_word(run(u_end, &lower));
        }
    }
    // 3. \p{N}{1,3} (left-aligned, or right-aligned in groups of 3 for Tekken v15)
    if at(i) == Some(Number) {
        if right_align_digits {
            let end = run(i, &|k: usize| at(k) == Some(Number));
            let rem = (end - i) % 3;
            return i + if rem == 0 { 3 } else { rem };
        }
        let mut k = i + 1;
        while k < n && k < i + 3 && cls[k] == Number {
            k += 1;
        }
        return k;
    }
    // 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
    let k = if chars[i] == ' ' && other(i + 1) {
        i + 1
    } else {
        i
    };
    if other(k) {
        let mut k = run(k, &other);
        while k < n && matches!(chars[k], '\r' | '\n' | '/') {
            k += 1;
        }
        return k;
    }
    // 5-7. whitespace runs
    if cls[i] == Space {
        let j = run(i, &|k: usize| at(k) == Some(Space));
        // \s*[\r\n]+
        if let Some(q) = (i..j).rev().find(|&q| matches!(chars[q], '\r' | '\n')) {
            return q + 1;
        }
        // \s+(?!\S)
        if j == n {
            return j;
        }
        if j - 1 > i {
            return j - 1;
        }
        // \s+
        return j;
    }
    i + 1
}

fn match_letter_case_at(chars: &[char], cls: &[CharClass], i: usize) -> usize {
    match_letter_case_core(chars, cls, i, true, false)
}

fn match_tekken_v15_at(chars: &[char], cls: &[CharClass], i: usize) -> usize {
    match_letter_case_core(chars, cls, i, false, true)
}

/// Parses `<0xNN>` uppercase hex fallback byte tokens (SentencePiece / Gemma 4).
fn parse_hex_byte_token(s: &str) -> Option<u8> {
    let b = s.as_bytes();
    if b.len() != 6 || b[0] != b'<' || b[1] != b'0' || b[2] != b'x' || b[5] != b'>' {
        return None;
    }
    let hex = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    Some((hex(b[3])? << 4) | hex(b[4])?)
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
struct MergeCand {
    rank: i32,
    pos: usize,
    a: i32,
    b: i32,
}

impl Ord for MergeCand {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap order: lowest rank first, then leftmost pos
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.pos.cmp(&self.pos))
    }
}

impl PartialOrd for MergeCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

const FLAG_ADDED: u8 = 1;
const FLAG_SPECIAL: u8 = 2;
const FLAG_BYTE_FALLBACK: u8 = 4;

/// The pre-tokenizer a `tokenizer.json` (or `tekken.json`) names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pretok {
    /// The Qwen2 / Qwen3.5 pattern (with or without `\p{M}` in the letter runs).
    Qwen { include_marks: bool },
    /// The letter-case pattern.
    LetterCase,
    /// Tekken v15 letter-case pattern (no contractions, right-aligned 3-digit grouping).
    TekkenV15,
}

/// Which ASCII bytes may precede a cut before a space or newline in character BPE.
/// A merge spells the concatenation of its operands. The first merge across
/// any cut must therefore have that exact suffix and prefix, even if both
/// sides have already merged. Ranks and left-to-right ties within each piece
/// keep their order when merges in other pieces are omitted.
struct FallbackCuts([u8; 128]);

impl FallbackCuts {
    const SPACE: u8 = 1;
    const LINE: u8 = 2;

    // TODO(rusty-bends-overhaul): each side of a cut starts as one known character
    // token and no merge can join the two, even via longer operands.
    fn new(vocab: &HashMap<String, i32>, pieces: &[String], flags: &[u8]) -> Option<Self> {
        // An id with two spellings would break the concatenation argument.
        if vocab.iter().any(|(s, &id)| s.is_empty() || pieces.get(id as usize) != Some(s)) {
            return None;
        }
        let ordinary = |s: &str| vocab.get(s).is_some_and(|&id| flags[id as usize] & FLAG_ADDED == 0);
        let mut following = 0;
        if ordinary("▁") {
            following |= Self::SPACE;
        }
        if ordinary("\n") {
            following |= Self::LINE;
        }
        let mut cuts = Self([0; 128]);
        for b in 0..=127u8 {
            // A space is normalized to ▁. Never separate a run of spaces.
            if b != b' ' && ordinary(&(b as char).to_string()) {
                cuts.0[b as usize] = following;
            }
        }
        Some(cuts)
    }

    fn exclude(&mut self, left: &str, right: &str) {
        if let Some(&b) = left.as_bytes().last() {
            if b.is_ascii() {
                if right.starts_with('▁') {
                    self.0[b as usize] &= !Self::SPACE;
                } else if right.starts_with('\n') {
                    self.0[b as usize] &= !Self::LINE;
                }
            }
        }
    }
}

pub struct Tokenizer {
    byte_fallback: bool,
    cuts: Option<FallbackCuts>,
    /// The normalizer is Unicode NFC (applied to the text between added tokens).
    nfc: bool,
    pretok: Pretok,
    /// A piece that is a whole vocabulary entry is that entry (the model's `ignore_merges`).
    ignore_merges: bool,
    /// ByteLevel: the alphabet character of each byte.
    byte_char: [char; 256],
    vocab: HashMap<String, i32>,
    id_bytes: Vec<Vec<u8>>,
    id_piece: Vec<String>,
    id_flags: Vec<u8>,
    merges: HashMap<u64, (i32, i32)>,
    byte_id: [i32; 256],
    added: Vec<AddedToken>,
    added_first_byte: [bool; 256],
    piece_cache: Mutex<HashMap<String, Vec<i32>>>,
    /// A tiktoken rank table (token bytes -> rank = id): merges follow the rank of the joined
    /// bytes instead of `merges`.
    tiktoken: Option<HashMap<Vec<u8>, i32>>,
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    rattle_merges: std::sync::OnceLock<gaudium_rattle::tokenizer::bpe::MergeTable>,
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    rattle_ranks: std::sync::OnceLock<gaudium_rattle::tokenizer::bpe::RankTable>,
}

impl Tokenizer {
    /// Loads a Hugging Face `tokenizer.json` from disk.
    pub fn from_file(path: &Path) -> Result<Self, TokenizerError> {
        let text = std::fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }

    /// Open a checkpoint's tokenizer, naming its source file on failure.
    /// Callers handling embedded tokenizers select the source first.
    pub fn open_checkpoint_dir(dir: &Path) -> Result<Self, String> {
        Self::from_model_dir(dir).map_err(|e| {
            let path = match tokenizer_file_of_dir(dir) {
                Some(TokenizerFile::Json(p) | TokenizerFile::Tiktoken(p) | TokenizerFile::Tekken(p)) => p,
                None => dir.join("tokenizer.json"),
            };
            format!("{}: {e}", path.display())
        })
    }

    /// Loads a model directory's tokenizer: its `tokenizer.json`; without one its tiktoken rank
    /// table (`tiktoken.model`, the Qwen4 form); without that its Tekken v15 table (`tekken.json`,
    /// NemoChonk); without any the compatibility copy `tokenizer-compat/tokenizer.json`. See
    /// [`tokenizer_file_of_dir`].
    pub fn from_model_dir(dir: &Path) -> Result<Self, TokenizerError> {
        match tokenizer_file_of_dir(dir) {
            Some(TokenizerFile::Json(p)) => Self::from_file(&p),
            Some(TokenizerFile::Tiktoken(_)) => Self::from_tiktoken_dir(dir),
            Some(TokenizerFile::Tekken(p)) => Self::from_tekken_file(&p),
            None => Err(TokenizerError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!(
                    "{} has no tokenizer.json, {}, {} or tokenizer-compat/tokenizer.json",
                    dir.display(),
                    tiktoken::TIKTOKEN_FILE,
                    tekken::TEKKEN_FILE
                ),
            ))),
        }
    }

    /// Parses a `tokenizer.json` string.
    pub fn from_json_str(text: &str) -> Result<Self, TokenizerError> {
        let root = parse_json(text).map_err(|e| TokenizerError::Format(format!("json: {e}")))?;
        let model = root
            .get("model")
            .ok_or_else(|| TokenizerError::Format("missing model object".into()))?;
        let mtype = model
            .get("type")
            .and_then(|v| v.as_str())
            .unwrap_or_default();
        if mtype != "BPE" {
            return Err(TokenizerError::Format(format!(
                "unsupported tokenizer model type '{mtype}' (expected BPE)"
            )));
        }
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| TokenizerError::Format("missing model.vocab".into()))?;

        let added_arr = root
            .get("added_tokens")
            .and_then(|v| v.as_array())
            .unwrap_or(&[]);

        let mut max_id: i32 = -1;
        for (_, v) in vocab_obj {
            let id = v
                .as_i64()
                .ok_or_else(|| TokenizerError::Format("non-integer vocab id".into()))?
                as i32;
            if id > max_id {
                max_id = id;
            }
        }
        for a in added_arr {
            if let Some(id) = a.get("id").and_then(|v| v.as_i64()) {
                let id = id as i32;
                if id > max_id {
                    max_id = id;
                }
            }
        }
        if max_id < 0 {
            return Err(TokenizerError::Format("empty vocabulary".into()));
        }

        let n_ids = (max_id as usize) + 1;
        let mut vocab = HashMap::with_capacity(vocab_obj.len() + added_arr.len());
        let mut id_bytes = vec![Vec::new(); n_ids];
        let mut id_piece = vec![String::new(); n_ids];
        let mut id_flags = vec![0u8; n_ids];
        let mut byte_id = [-1i32; 256];

        let byte_fallback = model
            .get("byte_fallback")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let (b2cp, cp2b) = byte_level_tables();
        let ignore_merges = model
            .get("ignore_merges")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        for (piece, v) in vocab_obj {
            let id = v.as_i64().unwrap() as i32;
            if id < 0 {
                continue;
            }
            let uid = id as usize;
            vocab.insert(piece.clone(), id);
            id_piece[uid] = piece.clone();
            if byte_fallback {
                if let Some(b) = parse_hex_byte_token(piece) {
                    id_bytes[uid] = vec![b];
                    byte_id[b as usize] = id;
                    id_flags[uid] |= FLAG_BYTE_FALLBACK;
                } else {
                    let decoded = piece.replace('\u{2581}', " ");
                    id_bytes[uid] = decoded.into_bytes();
                }
            } else {
                let mut raw = Vec::with_capacity(piece.len());
                for ch in piece.chars() {
                    if let Some(&b) = cp2b.get(&(ch as u32)) {
                        raw.push(b);
                    } else {
                        // Some checkpoints include raw Unicode added tokens in vocab
                        let mut buf = [0u8; 4];
                        raw.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
                if raw.len() == 1 && piece.chars().count() == 1 {
                    byte_id[raw[0] as usize] = id;
                }
                id_bytes[uid] = raw;
            }
        }

        // Parse added_tokens
        let mut added = Vec::with_capacity(added_arr.len());
        let mut added_first_byte = [false; 256];
        for a in added_arr {
            let Some(id) = a.get("id").and_then(|v| v.as_i64()).map(|x| x as i32) else {
                continue;
            };
            let Some(content) = a.get("content").and_then(|v| v.as_str()) else {
                continue;
            };
            let special = a.get("special").and_then(|v| v.as_bool()).unwrap_or(false);
            if id >= 0 && (id as usize) < n_ids {
                let uid = id as usize;
                id_bytes[uid] = content.as_bytes().to_vec();
                id_piece[uid] = content.to_string();
                id_flags[uid] |= FLAG_ADDED;
                if special {
                    id_flags[uid] |= FLAG_SPECIAL;
                }
            }
            vocab.insert(content.to_string(), id);
            if let Some(&first) = content.as_bytes().first() {
                added_first_byte[first as usize] = true;
            }
            added.push(AddedToken {
                id,
                content: content.to_string(),
                special,
            });
        }
        // Sort longest first so leftmost-longest wins
        added.sort_by_key(|a| std::cmp::Reverse(a.content.len()));

        // Parse merges (supports both `"a b"` string and `["a", "b"]` pair array)
        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .ok_or_else(|| TokenizerError::Format("missing model.merges".into()))?;
        let mut cuts = if byte_fallback {
            FallbackCuts::new(&vocab, &id_piece, &id_flags)
        } else {
            None
        };
        let mut merges = HashMap::with_capacity(merges_arr.len());
        let mut joined = String::new();
        for (rank, entry) in merges_arr.iter().enumerate() {
            let (left, right): (&str, &str) = if let Some(s) = entry.as_str() {
                let Some(sp) = s.find(' ') else { continue };
                (&s[..sp], &s[sp + 1..])
            } else if let Some(arr) = entry.as_array() {
                if arr.len() != 2 {
                    continue;
                }
                let (Some(l), Some(r)) = (arr[0].as_str(), arr[1].as_str()) else {
                    continue;
                };
                (l, r)
            } else {
                continue;
            };
            let (Some(&a), Some(&b)) = (vocab.get(left), vocab.get(right)) else {
                continue;
            };
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            if let Some(&ab) = vocab.get(&joined) {
                merges.insert(pair_key(a, b), (rank as i32, ab));
                if let Some(cuts) = &mut cuts {
                    cuts.exclude(left, right);
                }
            }
        }

        // Detect whether pre-tokenizer regex includes Unicode marks \p{M} (Qwen3.5 vs Qwen2/Qwen3),
        // or is the letter-case pattern
        let mut include_marks = false;
        let mut letter_case = false;
        if let Some(pt) = root.get("pre_tokenizer") {
            if let Some(list) = pt.get("pretokenizers").and_then(|v| v.as_array()) {
                for p in list {
                    if p.get("type").and_then(|v| v.as_str()) == Some("Split") {
                        if let Some(re) = p
                            .get("pattern")
                            .and_then(|pat| pat.get("Regex"))
                            .and_then(|v| v.as_str())
                        {
                            if re.contains("\\p{M}") {
                                include_marks = true;
                            }
                            if re == LETTER_CASE_PATTERN {
                                letter_case = true;
                            }
                        }
                    }
                }
            }
        }

        if !byte_fallback {
            for (b, &id) in byte_id.iter().enumerate() {
                if id < 0 {
                    return Err(TokenizerError::Format(format!(
                        "ByteLevel vocab missing single-byte token for 0x{b:02X}"
                    )));
                }
            }
        }

        let mut byte_char = ['\0'; 256];
        for (slot, &cp) in byte_char.iter_mut().zip(b2cp.iter()) {
            *slot = char::from_u32(cp).unwrap_or('\0');
        }
        // the normalizer: NFC, alone or in a sequence
        let is_nfc = |n: &JsonValue| n.get("type").and_then(|v| v.as_str()) == Some("NFC");
        let nfc = root.get("normalizer").is_some_and(|n| {
            is_nfc(n)
                || n.get("normalizers")
                    .and_then(|v| v.as_array())
                    .is_some_and(|l| l.iter().any(is_nfc))
        });
        Ok(Self {
            byte_fallback,
            cuts,
            nfc,
            pretok: if letter_case {
                Pretok::LetterCase
            } else {
                Pretok::Qwen { include_marks }
            },
            ignore_merges,
            byte_char,
            vocab,
            id_bytes,
            id_piece,
            id_flags,
            merges,
            byte_id,
            added,
            added_first_byte,
            piece_cache: Mutex::new(HashMap::new()),
            tiktoken: None,
            #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
            rattle_merges: std::sync::OnceLock::new(),
            #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
            rattle_ranks: std::sync::OnceLock::new(),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_bytes.len()
    }

    pub fn token_id(&self, token_text: &str) -> Option<i32> {
        self.vocab.get(token_text).copied()
    }

    pub fn is_special(&self, id: i32) -> bool {
        id >= 0
            && (id as usize) < self.id_flags.len()
            && (self.id_flags[id as usize] & FLAG_SPECIAL) != 0
    }

    pub fn is_added(&self, id: i32) -> bool {
        id >= 0
            && (id as usize) < self.id_flags.len()
            && (self.id_flags[id as usize] & FLAG_ADDED) != 0
    }

    pub fn token_bytes(&self, id: i32) -> &[u8] {
        if id >= 0 && (id as usize) < self.id_bytes.len() {
            &self.id_bytes[id as usize]
        } else {
            &[]
        }
    }

    pub fn token_piece(&self, id: i32) -> &str {
        if id >= 0 && (id as usize) < self.id_piece.len() {
            &self.id_piece[id as usize]
        } else {
            ""
        }
    }

    /// Encodes `text` into token IDs. When `parse_special` is true, added tokens (such as
    /// `<|im_start|>`, `<|im_end|>`) are matched greedily (leftmost-longest) before BPE.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<i32> {
        if !parse_special {
            let mut out = Vec::with_capacity(text.len() / 3 + 4);
            self.encode_plain(text, &mut out);
            return out;
        }
        self.encode_around(text, &[])
    }

    /// [`Self::encode`] with special tokens, except in the byte ranges `plain` (in order,
    /// disjoint): no added token is read there or across their edge, and their characters join the
    /// ordinary text around them.
    // TODO(rusty-bends-overhaul): no emitted added token covers a byte of a plain range, and with
    // no range every id is that of `encode`.
    pub fn encode_around(&self, text: &str, plain: &[std::ops::Range<usize>]) -> Vec<i32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 4);
        if self.added.is_empty() {
            self.encode_plain(text, &mut out);
            return out;
        }
        let bytes = text.as_bytes();
        let mut seg = 0usize;
        let mut i = 0usize;
        let mut plain = plain.iter().peekable();
        while i < bytes.len() {
            let mut end = bytes.len();
            if let Some(r) = plain.peek() {
                if i >= r.start {
                    i = i.max(r.end);
                    plain.next();
                    continue;
                }
                end = r.start;
            }
            if self.added_first_byte[bytes[i] as usize] {
                let mut hit: Option<&AddedToken> = None;
                for tok in &self.added {
                    if bytes[i..end].starts_with(tok.content.as_bytes()) {
                        hit = Some(tok);
                        break;
                    }
                }
                if let Some(tok) = hit {
                    if i > seg {
                        self.encode_plain(&text[seg..i], &mut out);
                    }
                    out.push(tok.id);
                    i += tok.content.len();
                    seg = i;
                    continue;
                }
            }
            i += 1;
        }
        if seg < text.len() {
            self.encode_plain(&text[seg..], &mut out);
        }
        out
    }

    /// The tokens that are matched in the text before it is split into words.
    pub fn added_tokens(&self) -> impl Iterator<Item = &AddedToken> {
        self.added.iter()
    }

    /// The added tokens that stand for an attachment or mark its ends: one word of the token's
    /// name is a kind of medium. A model may name others in its configuration.
    pub fn media_tokens(&self) -> impl Iterator<Item = &str> {
        const KINDS: [&str; 7] = ["image", "img", "video", "vid", "audio", "vision", "patch"];
        let names = |t: &str| {
            t.split(|c: char| !c.is_ascii_alphanumeric())
                .any(|w| KINDS.iter().any(|k| w.eq_ignore_ascii_case(k)))
        };
        self.added.iter().map(|t| t.content.as_str()).filter(move |t| names(t))
    }

    /// Encodes one chat-protocol segment. `allow_special`: the segment is protocol scaffolding,
    /// and the special-token strings in it are those tokens; otherwise it is data, and a
    /// special-looking string in it (`<think>` in a user's text) is encoded as ordinary text.
    pub fn encode_segment(&self, text: &str, allow_special: bool) -> Vec<i32> {
        self.encode(text, allow_special)
    }

    /// Encodes text with no added-token matching.
    fn encode_plain(&self, seg: &str, out: &mut Vec<i32>) {
        if seg.is_empty() {
            return;
        }
        if self.byte_fallback {
            let mut start = 0;
            if let Some(cuts) = &self.cuts {
                for (i, pair) in seg.as_bytes().windows(2).enumerate() {
                    let bit = match pair[1] {
                        b' ' => FallbackCuts::SPACE,
                        b'\n' => FallbackCuts::LINE,
                        _ => continue,
                    };
                    if pair[0].is_ascii() && cuts.0[pair[0] as usize] & bit != 0 {
                        self.fallback_piece(&seg[start..=i], out);
                        start = i + 1;
                    }
                }
            }
            self.fallback_piece(&seg[start..], out);
            return;
        }

        // ByteLevel BPE: the normalizer, then the pre-tokenization
        let normalized = if self.nfc {
            nfc::nfc(seg)
        } else {
            std::borrow::Cow::Borrowed(seg)
        };
        let seg: &str = &normalized;
        let ends = char_classes::split_piece_ends(seg, self.pretok);
        let mut start = 0usize;
        for end in ends {
            self.bpe_piece(&seg[start..end], out);
            start = end;
        }
    }

    fn fallback_piece(&self, seg: &str, out: &mut Vec<i32>) {
        self.cached_piece(seg, out, || {
            let mut ids = Vec::with_capacity(seg.len());
            let mut ch_buf = String::with_capacity(4);
            for ch in seg.chars() {
                ch_buf.clear();
                if ch == ' ' {
                    ch_buf.push('\u{2581}');
                } else {
                    ch_buf.push(ch);
                }
                if let Some(&id) = self.vocab.get(&ch_buf) {
                    if !self.is_added(id) {
                        ids.push(id);
                        continue;
                    }
                }
                let mut utf8 = [0u8; 4];
                for &b in ch.encode_utf8(&mut utf8).as_bytes() {
                    let bid = self.byte_id[b as usize];
                    if bid >= 0 {
                        ids.push(bid);
                    }
                }
            }
            self.merge_all(&mut ids);
            ids
        });
    }

    fn bpe_piece(&self, piece: &str, out: &mut Vec<i32>) {
        let raw = piece.as_bytes();
        if raw.len() == 1 {
            out.push(self.byte_id[raw[0] as usize]);
            return;
        }
        if self.ignore_merges {
            let word: String = raw.iter().map(|&b| self.byte_char[b as usize]).collect();
            if let Some(&id) = self.vocab.get(&word) {
                if !self.is_added(id) {
                    out.push(id);
                    return;
                }
            }
        }
        self.cached_piece(piece, out, || match &self.tiktoken {
            Some(ranks) => {
                let mut ids = Vec::with_capacity(raw.len());
                #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
                {
                    let table = self
                        .rattle_ranks
                        .get_or_init(|| gaudium_rattle::tokenizer::bpe::RankTable::from_map(ranks));
                    tiktoken::tiktoken_merge_cached(ranks, Some(table), raw, &mut ids);
                }
                #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
                tiktoken::tiktoken_merge(ranks, raw, &mut ids);
                ids
            }
            None => {
                let mut ids: Vec<i32> = raw.iter().map(|&b| self.byte_id[b as usize]).collect();
                self.merge_all(&mut ids);
                ids
            }
        });
    }

    fn cached_piece(&self, piece: &str, out: &mut Vec<i32>, merge: impl FnOnce() -> Vec<i32>) {
        let cacheable = piece.len() <= 64;
        if cacheable {
            if let Ok(guard) = self.piece_cache.lock() {
                if let Some(cached) = guard.get(piece) {
                    out.extend_from_slice(cached);
                    return;
                }
            }
        }
        let ids = merge();
        out.extend_from_slice(&ids);
        if cacheable {
            if let Ok(mut guard) = self.piece_cache.lock() {
                if guard.len() > 200_000 {
                    guard.clear();
                }
                guard.insert(piece.to_string(), ids);
            }
        }
    }

    #[cfg_attr(feature = "rattle", track_caller)]
    fn merge_all(&self, ids: &mut Vec<i32>) {
        if ids.len() < 2 {
            return;
        }
        #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
        {
            let table = self
                .rattle_merges
                .get_or_init(|| gaudium_rattle::tokenizer::bpe::MergeTable::from_map(&self.merges));
            let res = gaudium_both::both::run(
                gaudium_both::both::Part::Tokenizer,
                ids.len() * 4,
                || {
                    let mut v = ids.clone();
                    self.merge_all_in_rust(&mut v);
                    tiktoken::rattle::IdsOut(v)
                },
                || {
                    tiktoken::rattle::IdsOut(gaudium_rattle::tokenizer::bpe::bpe_merge_all(
                        table, ids,
                    ))
                },
            )
            .0;
            *ids = res;
            return;
        }
        #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
        self.merge_all_in_rust(ids);
    }

    fn merge_all_in_rust(&self, ids: &mut Vec<i32>) {
        let n = ids.len();
        if n < 2 {
            return;
        }
        let mut prev: Vec<isize> = (0..n).map(|k| k as isize - 1).collect();
        let mut next: Vec<isize> = (0..n)
            .map(|k| if k + 1 < n { (k + 1) as isize } else { -1 })
            .collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::with_capacity(n);

        for k in 0..n - 1 {
            if let Some(&(rank, _)) = self.merges.get(&pair_key(ids[k], ids[k + 1])) {
                heap.push(MergeCand {
                    rank,
                    pos: k,
                    a: ids[k],
                    b: ids[k + 1],
                });
            }
        }

        while let Some(c) = heap.pop() {
            if !alive[c.pos] {
                continue;
            }
            let q = next[c.pos];
            if q < 0 {
                continue;
            }
            let qu = q as usize;
            if ids[c.pos] != c.a || ids[qu] != c.b {
                continue;
            }
            let Some(&(_, merged)) = self.merges.get(&pair_key(c.a, c.b)) else {
                continue;
            };
            ids[c.pos] = merged;
            alive[qu] = false;
            let nq = next[qu];
            next[c.pos] = nq;
            if nq >= 0 {
                prev[nq as usize] = c.pos as isize;
            }
            let p = prev[c.pos];
            if p >= 0 {
                let pu = p as usize;
                if let Some(&(rank, _)) = self.merges.get(&pair_key(ids[pu], ids[c.pos])) {
                    heap.push(MergeCand {
                        rank,
                        pos: pu,
                        a: ids[pu],
                        b: ids[c.pos],
                    });
                }
            }
            if nq >= 0 {
                let nqu = nq as usize;
                if let Some(&(rank, _)) = self.merges.get(&pair_key(ids[c.pos], ids[nqu])) {
                    heap.push(MergeCand {
                        rank,
                        pos: c.pos,
                        a: ids[c.pos],
                        b: ids[nqu],
                    });
                }
            }
        }

        let mut res = Vec::with_capacity(n);
        let mut cur = 0isize;
        while cur >= 0 {
            res.push(ids[cur as usize]);
            cur = next[cur as usize];
        }
        *ids = res;
    }

    /// Decodes token IDs back to UTF-8 (replacing invalid byte sequences with U+FFFD).
    pub fn decode(&self, ids: &[i32], skip_special: bool) -> String {
        if self.byte_fallback {
            let mut out = String::new();
            let mut run = Vec::new();
            let mut nrun = 0usize;
            let flush = |run: &mut Vec<u8>, nrun: &mut usize, out: &mut String| {
                if *nrun == 0 {
                    return;
                }
                match std::str::from_utf8(run) {
                    Ok(s) => out.push_str(s),
                    Err(_) => {
                        for _ in 0..*nrun {
                            out.push('\u{FFFD}');
                        }
                    }
                }
                run.clear();
                *nrun = 0;
            };
            for &id in ids {
                if skip_special && self.is_special(id) {
                    continue;
                }
                if id >= 0
                    && (id as usize) < self.id_flags.len()
                    && (self.id_flags[id as usize] & FLAG_BYTE_FALLBACK) != 0
                {
                    run.extend_from_slice(self.token_bytes(id));
                    nrun += 1;
                } else {
                    flush(&mut run, &mut nrun, &mut out);
                    out.push_str(&String::from_utf8_lossy(self.token_bytes(id)));
                }
            }
            flush(&mut run, &mut nrun, &mut out);
            return out;
        }

        let mut raw = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if skip_special && self.is_special(id) {
                continue;
            }
            raw.extend_from_slice(self.token_bytes(id));
        }
        decode_utf8_lossy(&raw)
    }
}

#[cfg_attr(feature = "rattle", track_caller)]
fn decode_utf8_lossy(raw: &[u8]) -> String {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    return gaudium_both::both::run(
        gaudium_both::both::Part::Tokenizer,
        raw.len(),
        || String::from_utf8_lossy(raw).into_owned(),
        || gaudium_rattle::tokenizer::utf8_lossy_decode(raw),
    );
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    String::from_utf8_lossy(raw).into_owned()
}

fn split_piece_ends_in_rust(seg: &str, pretok: Pretok) -> Vec<usize> {
    if seg.is_empty() {
        return Vec::new();
    }
    let mut chars: Vec<char> = Vec::with_capacity(seg.len());
    let mut offs: Vec<usize> = Vec::with_capacity(seg.len() + 1);
    for (byte_idx, ch) in seg.char_indices() {
        chars.push(ch);
        offs.push(byte_idx);
    }
    offs.push(seg.len());

    let mut ends = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    match pretok {
        Pretok::Qwen { include_marks } => {
            while i < chars.len() {
                let e = match_pretok_at(&chars, i, include_marks);
                ends.push(offs[e]);
                i = e;
            }
        }
        Pretok::LetterCase => {
            let cls: Vec<CharClass> = chars.iter().map(|&c| char_class(c)).collect();
            while i < chars.len() {
                let e = match_letter_case_at(&chars, &cls, i);
                ends.push(offs[e]);
                i = e;
            }
        }
        Pretok::TekkenV15 => {
            let cls: Vec<CharClass> = chars.iter().map(|&c| char_class(c)).collect();
            while i < chars.len() {
                let e = match_tekken_v15_at(&chars, &cls, i);
                ends.push(offs[e]);
                i = e;
            }
        }
    }
    ends
}

/// The tokenizer file of a model directory, in the order [`Tokenizer::from_model_dir`] reads them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenizerFile {
    /// A Hugging Face `tokenizer.json` (the directory's own, or `tokenizer-compat/`'s).
    Json(std::path::PathBuf),
    /// A tiktoken rank table (`tiktoken.model`).
    Tiktoken(std::path::PathBuf),
    /// A Mistral Tekken v15 JSON file (`tekken.json`).
    Tekken(std::path::PathBuf),
}

/// The tokenizer file a model directory has: `tokenizer.json`, else `tiktoken.model` (the Qwen4
/// tokenizer: its ids for data that looks like a control token are the ones the model was trained
/// on, which the compatibility copy does not reproduce), else `tekken.json` (NemoChonk), else
/// `tokenizer-compat/tokenizer.json`.
pub fn tokenizer_file_of_dir(dir: &Path) -> Option<TokenizerFile> {
    let json = dir.join("tokenizer.json");
    if json.is_file() {
        return Some(TokenizerFile::Json(json));
    }
    let tk = dir.join(tiktoken::TIKTOKEN_FILE);
    if tk.is_file() {
        return Some(TokenizerFile::Tiktoken(tk));
    }
    let tekken = dir.join(tekken::TEKKEN_FILE);
    if tekken.is_file() {
        return Some(TokenizerFile::Tekken(tekken));
    }
    let compat = dir.join("tokenizer-compat").join("tokenizer.json");
    compat.is_file().then_some(TokenizerFile::Json(compat))
}

/// Returns the longest prefix byte length of `bytes` that ends on a complete UTF-8 sequence
/// (valid or invalid-but-terminated), holding back only a trailing incomplete multi-byte prefix.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn utf8_complete_prefix(bytes: &[u8]) -> usize {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    {
        struct PrefixOut(usize);
        impl gaudium_both::both::SameBits for PrefixOut {
            fn same_bits(&self, other: &Self) -> bool {
                self.0 == other.0
            }
        }
        return gaudium_both::both::run(
            gaudium_both::both::Part::Tokenizer,
            bytes.len(),
            || PrefixOut(utf8_complete_prefix_in_rust(bytes)),
            || PrefixOut(gaudium_rattle::tokenizer::utf8_complete_prefix(bytes)),
        )
        .0;
    }
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    utf8_complete_prefix_in_rust(bytes)
}

/// Pure-Rust UTF-8 complete-prefix helper used directly by per-token [`StreamDecoder::push`]
/// so post-grant CLI token streaming never enters `both::run`.
pub(crate) fn utf8_complete_prefix_in_rust(bytes: &[u8]) -> usize {
    let mut i = 0usize;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(_) => return bytes.len(),
            Err(e) => {
                i += e.valid_up_to();
                if let Some(err_len) = e.error_len() {
                    i += err_len;
                } else {
                    // Incomplete multi-byte sequence at end of buffer — hold back!
                    return i;
                }
            }
        }
    }
    i
}

/// Streaming incremental UTF-8 detokenizer that never splits multi-byte code points across chunks.
pub struct StreamDecoder<'a> {
    tok: &'a Tokenizer,
    pending: Vec<u8>,
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tok: &'a Tokenizer) -> Self {
        Self {
            tok,
            pending: Vec::new(),
        }
    }

    /// A decoder that continues one holding `pending` back (the bytes of an unfinished
    /// character, [`Self::pending`]), without touching that one.
    pub fn with_pending(tok: &'a Tokenizer, pending: &[u8]) -> Self {
        Self {
            tok,
            pending: pending.to_vec(),
        }
    }

    /// The bytes held back: the start of a character a later token finishes.
    pub fn pending(&self) -> &[u8] {
        &self.pending
    }

    pub fn push(&mut self, id: i32) -> String {
        self.pending.extend_from_slice(self.tok.token_bytes(id));
        let k = utf8_complete_prefix_in_rust(&self.pending);
        if k == 0 {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending[..k]).into_owned();
        self.pending.drain(..k);
        out
    }

    pub fn flush(&mut self) -> String {
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// Formats a single-turn user prompt with the Qwen3 ChatML template.
/// When `enable_thinking` is false, appends `<think>\n\n</think>\n\n` so Qwen3 answers directly.
pub fn format_qwen3_chat(
    user_prompt: &str,
    system_prompt: Option<&str>,
    enable_thinking: bool,
) -> String {
    let mut s = String::new();
    if let Some(sys) = system_prompt {
        if !sys.is_empty() {
            s.push_str("<|im_start|>system\n");
            s.push_str(sys);
            s.push_str("<|im_end|>\n");
        }
    }
    s.push_str("<|im_start|>user\n");
    s.push_str(user_prompt);
    s.push_str("<|im_end|>\n<|im_start|>assistant\n");
    if !enable_thinking {
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

/// Formats a single-turn user prompt with the Gemma 4 turn template:
/// `<bos>[<|turn>system\n[<|think|>\n]{system}<turn|>\n]<|turn>user\n{user}<turn|>\n<|turn>model\n`.
///
/// `close_empty_thought`: the model's template ends a non-thinking generation prompt with an empty
/// thought channel (`<|channel>thought\n<channel|>`); see [`gemma4_template_closes_thought`].
pub fn format_gemma4_chat(
    user_prompt: &str,
    system_prompt: Option<&str>,
    enable_thinking: bool,
    close_empty_thought: bool,
) -> String {
    let sys = system_prompt.map(str::trim).filter(|s| !s.is_empty());
    let mut s = String::from("<bos>");
    if enable_thinking || sys.is_some() {
        s.push_str("<|turn>system\n");
        if enable_thinking {
            s.push_str("<|think|>\n");
        }
        if let Some(sys) = sys {
            s.push_str(sys);
        }
        s.push_str("<turn|>\n");
    }
    s.push_str("<|turn>user\n");
    s.push_str(user_prompt.trim());
    s.push_str("<turn|>\n<|turn>model\n");
    if !enable_thinking && close_empty_thought {
        s.push_str("<|channel>thought\n<channel|>");
    }
    s
}

/// True when a Gemma 4 `chat_template.jinja` closes an empty thought channel after the generation
/// prompt of a non-thinking request (the larger sizes' templates do, the small sizes' do not).
pub fn gemma4_template_closes_thought(chat_template: &str) -> bool {
    chat_template.contains("<|channel>thought\\n<channel|>")
}

/// A byte-level tokenizer for tests: one token per byte (ids 0..=255) and the given added
/// tokens `(content, special)` from id 256 on.
#[cfg(any(test, feature = "test-support"))]
pub fn test_tokenizer(added: &[(&str, bool)]) -> Tokenizer {
    Tokenizer::from_json_str(&test_tokenizer_json(added)).unwrap()
}

/// The `tokenizer.json` text of [`test_tokenizer`].
#[cfg(any(test, feature = "test-support"))]
pub fn test_tokenizer_json(added: &[(&str, bool)]) -> String {
    let (b2cp, _) = byte_level_tables();
    let vocab: Vec<String> = b2cp
        .iter()
        .enumerate()
        .map(|(b, &cp)| {
            let ch = char::from_u32(cp).unwrap();
            format!("{}: {b}", crate::json::quote_json(&ch.to_string()))
        })
        .collect();
    let added: Vec<String> = added
        .iter()
        .enumerate()
        .map(|(i, (content, special))| {
            format!(
                "{{\"id\": {}, \"content\": {}, \"special\": {special}}}",
                256 + i,
                crate::json::quote_json(content)
            )
        })
        .collect();
    let json = format!(
        r#"{{"model": {{"type": "BPE", "vocab": {{{}}}, "merges": []}}, "added_tokens": [{}],
            "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [
              {{"type": "Split", "pattern": {{"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|\\p{{N}}| ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}}}]}}}}"#,
        vocab.join(", "),
        added.join(", ")
    );
    json
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::JsonValue;

    #[test]
    fn a_plain_range_holds_no_added_token_and_the_rest_encodes_as_before() {
        let tok = test_tokenizer(&[("<|a|>", true), ("<|b|>", true), ("<|a|><|b|>", true)]);
        let text = "x<|a|><|b|>y<|b|>";
        assert_eq!(tok.encode_around(text, &[]), tok.encode(text, true));
        let ids = |parts: &[(&str, bool)]| parts.iter().flat_map(|&(t, special)| tok.encode(t, special)).collect::<Vec<_>>();
        // a longer token does not reach into the range, and the next one is read again
        assert_eq!(tok.encode_around(text, &[6..11]), ids(&[("x", false), ("<|a|>", true), ("<|b|>y", false), ("<|b|>", true)]));
        assert_eq!(tok.encode_around(text, &[1..6, 6..11]), ids(&[("x<|a|><|b|>y", false), ("<|b|>", true)]));
        assert_eq!(tok.encode_around(text, &[0..text.len()]), tok.encode(text, false));
        assert_eq!(tok.media_tokens().count(), 0);
        let tok = test_tokenizer(&[("<|vid_start|>", true), ("<image|>", true), ("<|video_pad|>", true), ("<|im_start|>", true), ("<divide>", true)]);
        assert_eq!(tok.media_tokens().collect::<Vec<_>>(), ["<|vid_start|>", "<|video_pad|>", "<image|>"]);
    }

    // A crossing merge only becomes visible after both operands have grown.
    const FALLBACK: &str = r#"{
        "model":{"type":"BPE","byte_fallback":true,
            "vocab":{"a":0,"b":1,"▁":2,"\n":3,"ab":4,"▁a":5,"ab▁a":6,
                     "▁▁":7,"\n\n":8,"b\n":9,"<0xC3>":10,"<0xA9>":11,"<m>":12},
            "merges":[["a","b"],["▁","a"],["ab","▁a"],["▁","▁"],["\n","\n"],["b","\n"]]},
        "added_tokens":[{"id":12,"content":"<m>","special":true}]
    }"#;

    #[test]
    fn character_cuts_exclude_crossing_merges_and_missing_or_aliased_characters() {
        let t = Tokenizer::from_json_str(FALLBACK).unwrap();
        assert_eq!(t.encode("ab a", false), [6]);
        assert_eq!(t.encode("ab? a", false), [6]); // no token for '?'
        assert_eq!(t.encode("b\n", false), [9]);
        assert_eq!(t.encode("  \n\né", false), [7, 8, 10, 11]);
        assert_eq!(t.encode("a a a\na", false), [0, 5, 5, 3, 0]);
        let cache = t.piece_cache.lock().unwrap();
        assert_eq!(cache[" a"], [5]);
        assert_eq!(cache["\na"], [3, 0]);
        let alias = FALLBACK.replace("\"a\":0", "\"x\":1,\"a\":0");
        let t = Tokenizer::from_json_str(&alias).unwrap();
        assert!(t.cuts.is_none());
        assert_eq!(t.encode("ax a", false), [6]);
    }

    #[test]
    fn character_pieces_match_one_heap_across_edits_and_special_tokens() {
        let t = Tokenizer::from_json_str(FALLBACK).unwrap();
        let mut whole = Tokenizer::from_json_str(FALLBACK).unwrap();
        whole.cuts = None;
        let mut state = 2026u32;
        for n in 0..128 {
            let mut text = String::new();
            for _ in 0..n {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                match state >> 28 {
                    0 => text.push(char::from_u32(state % 0x110000).unwrap_or('�')),
                    1 => text.push_str("<m>"),
                    2 => text.push_str("ab a"),
                    3 => text.push_str("é▁"),
                    4..=6 => text.push('\n'),
                    7..=9 => text.push(' '),
                    10..=12 => text.push('a'),
                    _ => text.push('b'),
                }
            }
            for special in [false, true] {
                assert_eq!(t.encode(&text, special), whole.encode(&text, special));
            }
            text.push_str(" a<m>ab a");
            let plain = [text.len() - 7..text.len()];
            assert_eq!(t.encode_around(&text, &plain), whole.encode_around(&text, &plain));
        }
        for text in [" ".repeat(4097), "\n".repeat(4097), "ab a".repeat(1024)] {
            assert_eq!(t.encode(&text, true), whole.encode(&text, true));
        }
    }

    fn synthetic_byte_level_tokenizer() -> Tokenizer {
        Tokenizer::from_json_str(&synthetic_json()).unwrap()
    }

    /// The `tokenizer.json` text of [`synthetic_byte_level_tokenizer`].
    fn synthetic_json() -> String {
        let (b2cp, _) = byte_level_tables();
        let mut vocab_entries = Vec::new();
        for (b, &cp) in b2cp.iter().enumerate() {
            let ch = char::from_u32(cp).unwrap();
            let esc = match ch {
                '"' => "\\\"".to_string(),
                '\\' => "\\\\".to_string(),
                _ => ch.to_string(),
            };
            vocab_entries.push(format!("\"{esc}\": {b}"));
        }
        // Add merged tokens: "he"=256, "ll"=257, "he"+"ll"="hell"=258, "hell"+"o"="hello"=259
        vocab_entries.push("\"he\": 256".into());
        vocab_entries.push("\"ll\": 257".into());
        vocab_entries.push("\"hell\": 258".into());
        vocab_entries.push("\"hello\": 259".into());

        let json = format!(
            r#"{{
              "model": {{
                "type": "BPE",
                "vocab": {{{}}},
                "merges": [["h","e"], ["l","l"], ["he","ll"], ["hell","o"]]
              }},
              "added_tokens": [
                {{"id": 260, "content": "<|im_start|>", "special": true}},
                {{"id": 261, "content": "<|im_end|>", "special": true}}
              ],
              "pre_tokenizer": {{
                "type": "Sequence",
                "pretokenizers": [
                  {{"type": "Split", "pattern": {{"Regex": "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{{L}}\\p{{N}}]?\\p{{L}}+|\\p{{N}}| ?[^\\s\\p{{L}}\\p{{N}}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"}}}}
                ]
              }}
            }}"#,
            vocab_entries.join(", ")
        );
        json.trim_start().to_string()
    }

    #[test]
    fn bpe_merges_and_special_tokens_roundtrip() {
        let tok = synthetic_byte_level_tokenizer();
        let ids = tok.encode("<|im_start|>hello<|im_end|>", true);
        assert_eq!(ids, vec![260, 259, 261]);
        assert_eq!(tok.decode(&ids, false), "<|im_start|>hello<|im_end|>");
        assert_eq!(tok.decode(&ids, true), "hello");
    }

    #[test]
    fn gemma4_chat_template_forms() {
        assert_eq!(
            format_gemma4_chat(" Hi there \n", None, false, false),
            "<bos><|turn>user\nHi there<turn|>\n<|turn>model\n"
        );
        assert_eq!(
            format_gemma4_chat("Hi", None, false, true),
            "<bos><|turn>user\nHi<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        assert_eq!(
            format_gemma4_chat("Hi", Some("Be brief."), true, true),
            "<bos><|turn>system\n<|think|>\nBe brief.<turn|>\n<|turn>user\nHi<turn|>\n<|turn>model\n"
        );
        assert!(gemma4_template_closes_thought(
            "{{- '<|turn>model\\n' -}}{%- if not enable_thinking -%}{{- '<|channel>thought\\n<channel|>' -}}"
        ));
        assert!(!gemma4_template_closes_thought("{{- '<|turn>model\\n' -}}"));
    }

    /// The letter-case pre-tokenizer's split of `seg`.
    fn letter_case_split(seg: &str) -> Vec<&str> {
        let chars: Vec<char> = seg.chars().collect();
        let offs: Vec<usize> = seg
            .char_indices()
            .map(|(b, _)| b)
            .chain([seg.len()])
            .collect();
        let cls: Vec<CharClass> = chars.iter().map(|&c| char_class(c)).collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let e = match_letter_case_at(&chars, &cls, i);
            assert!(e > i);
            out.push(&seg[offs[i]..offs[e]]);
            i = e;
        }
        out
    }

    /// The reference library's NFC and Qwen split pieces on scripts with marks, decomposed
    /// accents, jamo and emoji (`tests/data/tokenizer/make_qwen_fixture.py`).
    #[test]
    fn qwen_normalizer_and_splits_match_the_reference() {
        let cases = parse_json(include_str!("../tests/data/tokenizer/qwen_cases.json")).unwrap();
        let split = |text: &str, marks: bool| -> Vec<String> {
            let chars: Vec<char> = text.chars().collect();
            let mut out = Vec::new();
            let mut i = 0;
            while i < chars.len() {
                let e = match_pretok_at(&chars, i, marks);
                out.push(chars[i..e].iter().collect());
                i = e;
            }
            out
        };
        let strs = |v: &JsonValue| -> Vec<String> {
            v.as_array().unwrap().iter().map(|p| p.as_str().unwrap().to_string()).collect()
        };
        let mut n = 0;
        for case in cases.get("cases").unwrap().as_array().unwrap() {
            let text = case.get("text").unwrap().as_str().unwrap();
            assert_eq!(nfc::nfc(text), case.get("nfc").unwrap().as_str().unwrap(), "NFC of {text:?}");
            assert_eq!(split(text, false), strs(case.get("qwen2").unwrap()), "Qwen2 pieces of {text:?}");
            assert_eq!(split(text, true), strs(case.get("qwen35").unwrap()), "Qwen3.5 pieces of {text:?}");
            n += 1;
        }
        assert!(n >= 20, "{n} cases");
    }

    #[test]
    fn an_nfc_normalizer_composes_before_the_split() {
        let mut nfc_json = String::from(r#"{"normalizer":{"type":"NFC"},"#);
        let plain = synthetic_json();
        nfc_json.push_str(&plain[1..]);
        let with = Tokenizer::from_json_str(&nfc_json).unwrap();
        let without = Tokenizer::from_json_str(&plain).unwrap();
        assert!(with.nfc && !without.nfc);
        // the decomposed and the composed spelling give the same ids with the normalizer
        assert_eq!(with.encode("e\u{301}", false), with.encode("\u{e9}", false));
        assert_ne!(without.encode("e\u{301}", false), without.encode("\u{e9}", false));
    }

    fn inkling2_cases() -> JsonValue {
        parse_json(include_str!("../tests/data/tokenizer/inkling2_cases.json")).unwrap()
    }

    #[test]
    fn letter_case_pieces_match_the_reference() {
        // the reference pre-tokenizer's pieces are byte-level text: map them back to bytes
        let (b2cp, cp2b) = byte_level_tables();
        let raw = |piece: &str| -> Vec<u8> { piece.chars().map(|c| cp2b[&(c as u32)]).collect() };
        let level = |bytes: &[u8]| -> String {
            bytes
                .iter()
                .map(|&b| char::from_u32(b2cp[b as usize]).unwrap())
                .collect()
        };
        let cases = inkling2_cases();
        let mut n = 0;
        for case in cases.get("encode").unwrap().as_array().unwrap() {
            for seg in case.get("pieces").unwrap().as_array().unwrap() {
                let want: Vec<&str> = seg
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| p.as_str().unwrap())
                    .collect();
                let bytes: Vec<u8> = want.iter().flat_map(|p| raw(p)).collect();
                let text = String::from_utf8(bytes).unwrap();
                let got: Vec<String> = letter_case_split(&text)
                    .iter()
                    .map(|p| level(p.as_bytes()))
                    .collect();
                assert_eq!(got, want, "{text:?}");
                n += 1;
            }
        }
        assert!(n > 300, "{n} segments");
        // the classes behind the pattern, spot-checked
        use CharClass::*;
        for (c, k) in [
            ('a', Lower),
            ('A', Upper),
            ('\u{1C5}', Upper),
            ('\u{2B0}', Both),
            ('\u{4E00}', Both),
            ('\u{301}', Mark),
            ('7', Number),
            ('\u{2160}', Number),
            (' ', Space),
            ('\u{3000}', Space),
            ('\u{200B}', Other),
            ('!', Other),
            ('\u{10FFFF}', Other),
        ] {
            assert_eq!(char_class(c), k, "{c:?}");
        }
    }

    /// Set `GAUDIUM_INKLING2_DIR` to an Inkling 2 model directory (its `tokenizer.json`).
    #[test]
    #[ignore = "needs GAUDIUM_INKLING2_DIR with the model's tokenizer.json"]
    fn inkling2_ids_match_the_reference() {
        let dir = std::env::var("GAUDIUM_INKLING2_DIR").expect("GAUDIUM_INKLING2_DIR");
        let tok = Tokenizer::from_model_dir(Path::new(&dir)).unwrap();
        assert!(tok.ignore_merges && tok.pretok == Pretok::LetterCase);
        let ids_of = |v: &JsonValue| -> Vec<i32> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect()
        };
        let cases = inkling2_cases();
        for case in cases.get("encode").unwrap().as_array().unwrap() {
            let text = case.get("text").unwrap().as_str().unwrap();
            let want = ids_of(case.get("ids").unwrap());
            assert_eq!(tok.encode(text, true), want, "{text:?}");
            assert_eq!(tok.decode(&want, false), text);
            // streaming: the pieces join to the text, never splitting a character
            let mut sd = StreamDecoder::new(&tok);
            let mut streamed = String::new();
            for &id in &want {
                streamed.push_str(&sd.push(id));
            }
            streamed.push_str(&sd.flush());
            assert_eq!(streamed, text);
        }
        for case in cases.get("decode").unwrap().as_array().unwrap() {
            let ids = ids_of(case.get("ids").unwrap());
            let skip = case.get("skip_special").unwrap().as_bool().unwrap();
            let want = case.get("text").unwrap().as_str().unwrap();
            assert_eq!(tok.decode(&ids, skip), want, "{ids:?}");
        }
    }

    #[test]
    fn stream_decoder_holds_incomplete_utf8() {
        let tok = synthetic_byte_level_tokenizer();
        // UTF-8 for U+1F600 (4 bytes: F0 9F 98 80)
        let bytes = "\u{1F600}".as_bytes();
        let ids: Vec<i32> = bytes.iter().map(|&b| b as i32).collect();
        let mut sd = StreamDecoder::new(&tok);
        assert_eq!(sd.push(ids[0]), "");
        assert_eq!(sd.push(ids[1]), "");
        assert_eq!(sd.push(ids[2]), "");
        assert_eq!(sd.push(ids[3]), "\u{1F600}");
        assert_eq!(sd.flush(), "");
    }

    #[test]
    fn differential_utf8_lossy_prefix_hex_and_bpe_merge_all() {
        let mut seed = 0x5554_4638_4250_4504u64;
        let mut next = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let v = (seed ^ (seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            v ^ (v >> 31)
        };

        // 2,000 adversarial & randomized raw byte sequences for utf8_complete_prefix and decode_utf8_lossy
        let tricky: &[&[u8]] = &[
            b"",
            b"hello",
            "\u{00E9}".as_bytes(),
            "\u{4E00}".as_bytes(),
            "\u{1F600}".as_bytes(),
            "\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}".as_bytes(),
            &[0x80],
            &[0xBF],
            &[0xC0, 0xAF],             // overlong 2-byte
            &[0xC1, 0xBF],             // overlong 2-byte
            &[0xC2],                   // incomplete 2-byte
            &[0xC2, 0x41],             // invalid 2nd byte
            &[0xE0, 0x80, 0xAF],       // overlong 3-byte
            &[0xE0, 0x9F, 0x80],       // overlong 3-byte
            &[0xE0, 0xA0],             // incomplete 3-byte
            &[0xED, 0xA0, 0x80],       // surrogate U+D800
            &[0xED, 0xBF, 0xBF],       // surrogate U+DFFF
            &[0xED, 0x9F],             // valid 2-byte prefix of U+D7FF (incomplete)
            &[0xF0, 0x80, 0x80, 0xAF], // overlong 4-byte
            &[0xF0, 0x8F, 0xBF, 0xBF], // overlong 4-byte
            &[0xF0, 0x90, 0x80],       // incomplete 4-byte
            &[0xF0, 0x9F, 0x41],       // broken 4-byte mid-sequence
            &[0xF4, 0x8F, 0xBF, 0xBF], // U+10FFFF (max valid)
            &[0xF4, 0x90, 0x80, 0x80], // > U+10FFFF (invalid)
            &[0xF5, 0x80, 0x80, 0x80], // invalid lead
            &[0xFF],
        ];
        for &buf in tricky {
            assert_eq!(utf8_complete_prefix(buf), utf8_complete_prefix_in_rust(buf));
            assert_eq!(decode_utf8_lossy(buf), String::from_utf8_lossy(buf));
        }
        for round in 0..2_000usize {
            let mut buf = Vec::new();
            let pieces = if round % 100 == 0 {
                400 + (next() as usize % 400) // long mixed 4-8 KiB buffers
            } else {
                1 + (next() as usize % 12)
            };
            for _ in 0..pieces {
                if next() % 3 == 0 {
                    buf.push(next() as u8);
                } else {
                    buf.extend_from_slice(tricky[next() as usize % tricky.len()]);
                }
            }
            assert_eq!(utf8_complete_prefix(&buf), utf8_complete_prefix_in_rust(&buf));
            assert_eq!(decode_utf8_lossy(&buf), String::from_utf8_lossy(&buf));
        }

        // All 256 valid <0xNN> tokens + malformed cases
        #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
        {
            for b in 0..=255u8 {
                let s = format!("<0x{b:02X}>");
                assert_eq!(
                    gaudium_rattle::tokenizer::parse_hex_byte_token(&s),
                    parse_hex_byte_token(&s)
                );
            }
            for bad in ["", "<0x0>", "<0x000>", "<0xab>", "<0xGG>", "<0X00>", "[0x00]", "<0x00", "0x00>"] {
                assert_eq!(
                    gaudium_rattle::tokenizer::parse_hex_byte_token(bad),
                    parse_hex_byte_token(bad)
                );
            }
        }

        // 600 randomized HF BPE pair-table merge sequences (lengths 0..=200, exercises >64 heap path)
        let mut tok = synthetic_byte_level_tokenizer();
        // Add richer overlapping merges (including ties and chains) on top of byte tokens
        let extra_merges = [
            (b'a' as i32, b'b' as i32, 10, 300),
            (b'b' as i32, b'c' as i32, 11, 301),
            (b'a' as i32, b'a' as i32, 12, 302),
            (300, b'c' as i32, 13, 303),
            (302, 302, 14, 304),
            (303, 300, 15, 305),
            (b'h' as i32, b'e' as i32, 0, 256),
            (b'l' as i32, b'l' as i32, 1, 257),
            (256, 257, 2, 258),
            (258, b'o' as i32, 3, 259),
            (259, 300, 16, 306),
        ];
        for (a, b, rank, merged) in extra_merges {
            tok.merges.insert(pair_key(a, b), (rank, merged));
        }
        let syms = [b'a' as i32, b'b' as i32, b'c' as i32, b'h' as i32, b'e' as i32, b'l' as i32, b'o' as i32, b'x' as i32];
        for round in 0..600usize {
            let len = if round % 15 == 0 {
                65 + (next() as usize % 136)
            } else {
                next() as usize % 40
            };
            let mut got: Vec<i32> = (0..len).map(|_| syms[next() as usize % syms.len()]).collect();
            let mut want = got.clone();
            tok.merge_all(&mut got);
            tok.merge_all_in_rust(&mut want);
            assert_eq!(got, want, "merge_all mismatch on round {round}");
        }
    }

    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    #[test]
    #[ignore = "speed benchmark: run in release mode with -- --ignored --nocapture"]
    fn rattle_speed_race() {
        use gaudium_both::both::race;
        use std::hint::black_box;

        let ascii_long = "The quick brown fox jumps over the lazy dog 1234567890! don't we're HTTPServer.\n".repeat(64);
        let unicode_long = "Cafe\u{301} q\u{301}\u{323} \u{1100}\u{1161}\u{11A8} \u{212B} Gr\u{fc}\u{df}e \u{1F600} 1234567890!\n".repeat(48);
        let invalid_utf8: Vec<u8> = [b"hello \xF0\x9F\x98\x80 world \xFF\xFE \xC0\xAF \xED\xA0\x80 end\n".as_slice(); 64].concat();

        let tk_table = tiktoken::tests::rank_table(&[
            "th", "in", "ink", "think", "he", "ll", "hello", " w", " wor", "ld", "ab", "bc", "abc", "abcd",
        ]);
        let tk_tok = Tokenizer::from_tiktoken_str(&tk_table, None).unwrap();
        let tk_ranks = tk_tok.tiktoken.as_ref().unwrap();
        let tk_rattle = gaudium_rattle::tokenizer::bpe::RankTable::from_map(tk_ranks);
        let bpe_piece = b"hello world think abcd hello world think abcd";

        let hf_tok = synthetic_byte_level_tokenizer();
        let hf_rattle = gaudium_rattle::tokenizer::bpe::MergeTable::from_map(&hf_tok.merges);
        let hf_ids: Vec<i32> = "hellohellohellohellohellohellohellohello".bytes().map(|b| b as i32).collect();

        let tekken_doc = tekken::tests::synthetic_tekken_json(
            40,
            &tekken::tests::synthetic_nemo_specials(),
            &["ab", "abc", "12", "23", "123", "234", "345", "456", "'s", "it"],
        );
        let tekken_vocab = tekken::split_top_level_sections_in_rust(&tekken_doc).unwrap().vocab.unwrap().to_string();

        println!("| Operation | Bytes | Rust | Rattle | Rattle/Rust |");
        println!("|---|---:|---:|---:|---:|");
        race("nfc_ascii", ascii_long.len(), || { black_box(nfc::nfc_in_rust(&ascii_long)); }, || { black_box(nfc::rattle::nfc(&ascii_long)); });
        race("nfc_unicode", unicode_long.len(), || { black_box(nfc::nfc_in_rust(&unicode_long)); }, || { black_box(nfc::rattle::nfc(&unicode_long)); });
        race("pretok_qwen35", ascii_long.len(), || { black_box(split_piece_ends_in_rust(&ascii_long, Pretok::Qwen { include_marks: true })); }, || { black_box(char_classes::rattle::split_piece_ends(&ascii_long, Pretok::Qwen { include_marks: true })); });
        race("pretok_letter_case", ascii_long.len(), || { black_box(split_piece_ends_in_rust(&ascii_long, Pretok::LetterCase)); }, || { black_box(char_classes::rattle::split_piece_ends(&ascii_long, Pretok::LetterCase)); });
        race("pretok_tekken_v15", unicode_long.len(), || { black_box(split_piece_ends_in_rust(&unicode_long, Pretok::TekkenV15)); }, || { black_box(char_classes::rattle::split_piece_ends(&unicode_long, Pretok::TekkenV15)); });
        race("tiktoken_parse_lines", tk_table.len(), || { black_box(tiktoken::parse_tiktoken_lines_in_rust(&tk_table).unwrap()); }, || { black_box(tiktoken::rattle::parse_lines(&tk_table).unwrap()); });
        race("tiktoken_merge", bpe_piece.len(), || { let mut o = Vec::with_capacity(bpe_piece.len()); tiktoken::tiktoken_merge_in_rust(tk_ranks, bpe_piece, &mut o); black_box(o); }, || { black_box(gaudium_rattle::tokenizer::bpe::tiktoken_merge(&tk_rattle, bpe_piece)); });
        race("bpe_merge_all", hf_ids.len() * 4, || { let mut v = hf_ids.clone(); hf_tok.merge_all_in_rust(&mut v); black_box(v); }, || { black_box(gaudium_rattle::tokenizer::bpe::bpe_merge_all(&hf_rattle, &hf_ids)); });
        race("tekken_split_sections", tekken_doc.len(), || { black_box(tekken::split_top_level_sections_in_rust(&tekken_doc).unwrap()); }, || { black_box(tekken::rattle::split_sections(&tekken_doc).unwrap()); });
        race("tekken_parse_vocab", tekken_vocab.len(), || { black_box(tekken::parse_tekken_vocab_in_rust(&tekken_vocab, 266).unwrap()); }, || { black_box(tekken::rattle::parse_vocab(&tekken_vocab, 266).unwrap()); });
        race("utf8_complete_prefix", invalid_utf8.len(), || { black_box(utf8_complete_prefix_in_rust(&invalid_utf8)); }, || { black_box(gaudium_rattle::tokenizer::utf8_complete_prefix(&invalid_utf8)); });
        race("utf8_lossy_decode", invalid_utf8.len(), || { black_box(String::from_utf8_lossy(&invalid_utf8).into_owned()); }, || { black_box(gaudium_rattle::tokenizer::utf8_lossy_decode(&invalid_utf8)); });
    }
}

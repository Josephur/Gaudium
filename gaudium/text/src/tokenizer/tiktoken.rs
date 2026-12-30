//! The tiktoken rank-table form of a byte-level BPE vocabulary (`tiktoken.model`), as the Qwen4
//! checkpoints ship it, and its special tokens from `tokenizer_config.json`.
//!
//! The file holds one line per base token: `<base64 of the token's bytes> <rank>`. The rank is
//! the token id, and it is also the merge priority: encoding a piece merges, again and again, the
//! adjacent pair whose joined bytes have the lowest rank (the leftmost on a tie), and a piece that
//! is a whole vocabulary entry is that entry without merging. The text is split into pieces by the
//! Qwen3.5 pattern (letters with their marks), with no normalizer.
//!
//! The ids from the end of the base table on are special-token slots (`RESERVED_SPECIAL_SLOTS` of
//! them, as the reference tokenizer reserves them): a slot named in the `added_tokens_decoder` of
//! `tokenizer_config.json` carries that name, any other is `<|reserved_token_<id>|>`.

use std::collections::{BinaryHeap, HashMap};
use std::path::Path;
use std::sync::Mutex;

use super::{
    byte_level_tables, AddedToken, MergeCand, Pretok, Tokenizer, TokenizerError, FLAG_ADDED,
    FLAG_SPECIAL,
};
use crate::base64;
use crate::json::{parse_json, JsonValue};

/// Special-token slots after the base table (the reference tokenizer's
/// `num_reserved_special_tokens`).
pub const RESERVED_SPECIAL_SLOTS: usize = 276;

/// The rank file's name in a model directory.
pub const TIKTOKEN_FILE: &str = "tiktoken.model";


/// The `(id, content, special)` entries of a `tokenizer_config.json`'s `added_tokens_decoder`.
fn added_tokens_of_config(config: &JsonValue) -> Result<Vec<(i32, String, bool)>, TokenizerError> {
    let Some(dec) = config.get("added_tokens_decoder") else {
        return Ok(Vec::new());
    };
    let entries = dec
        .as_object()
        .ok_or_else(|| TokenizerError::Format("added_tokens_decoder is not an object".into()))?;
    let mut out = Vec::with_capacity(entries.len());
    for (id, tok) in entries {
        let id: i32 = id
            .parse()
            .ok()
            .filter(|&i: &i32| i >= 0)
            .ok_or_else(|| TokenizerError::Format(format!("added token id '{id}'")))?;
        let content = match tok {
            JsonValue::Str(s) => s.clone(),
            _ => tok
                .get("content")
                .and_then(JsonValue::as_str)
                .ok_or_else(|| TokenizerError::Format(format!("added token {id} has no content")))?
                .to_string(),
        };
        let special = tok
            .get("special")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true);
        out.push((id, content, special));
    }
    Ok(out)
}

/// Resolve the companion special tokens the same way for tokenization
/// and for a checkpoint bound to the vocabulary.
pub fn config_of_dir(dir: &Path) -> Option<(&'static str, String)> {
    ["tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"]
        .into_iter()
        .find_map(|name| std::fs::read_to_string(dir.join(name)).ok().map(|s| (name, s)))
}

/// The lowest id of the tokens a model directory's `tokenizer_config.json` adds to its words
/// (none without the file or without any).
pub fn first_added_token(dir: &Path) -> Option<u32> {
    let config = parse_json(&config_of_dir(dir)?.1).ok()?;
    added_tokens_of_config(&config).ok()?.iter().map(|&(id, ..)| id as u32).min()
}

impl Tokenizer {
    /// Loads `tiktoken.model` of a model directory with the special tokens of the
    /// `tokenizer_config.json` beside it (or, without one, of `tokenizer-compat/`).
    pub fn from_tiktoken_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let ranks = std::fs::read_to_string(dir.join(TIKTOKEN_FILE))?;
        let config = config_of_dir(dir).map(|(_, text)| text);
        Self::from_tiktoken_str(&ranks, config.as_deref())
    }

    /// Parses a tiktoken rank table and (optionally) the text of a `tokenizer_config.json`.
    pub fn from_tiktoken_str(
        ranks_text: &str,
        config: Option<&str>,
    ) -> Result<Self, TokenizerError> {
        let parsed = parse_tiktoken_lines(ranks_text)?;
        let mut ranks: HashMap<Vec<u8>, i32> = HashMap::with_capacity(parsed.len());
        let mut max_rank: i64 = -1;
        for (bytes, rank, lineno) in parsed {
            if ranks.insert(bytes, rank).is_some() {
                return Err(TokenizerError::Format(format!(
                    "tiktoken line {lineno}: token bytes listed twice"
                )));
            }
            max_rank = max_rank.max(rank as i64);
        }
        if ranks.is_empty() {
            return Err(TokenizerError::Format("empty tiktoken rank table".into()));
        }
        let n_base = ranks.len();
        let config = match config {
            Some(t) => Some(
                parse_json(t)
                    .map_err(|e| TokenizerError::Format(format!("tokenizer_config.json: {e}")))?,
            ),
            None => None,
        };
        let known = match &config {
            Some(c) => added_tokens_of_config(c)?,
            None => Vec::new(),
        };

        // the special tokens: the reserved slots after the base table, named from the config
        let first_special = n_base as i32;
        let slot_end = first_special + RESERVED_SPECIAL_SLOTS as i32;
        let mut specials: Vec<(i32, String, bool)> = (first_special..slot_end)
            .map(|id| match known.iter().find(|(k, _, _)| *k == id) {
                Some((_, content, special)) => (id, content.clone(), *special),
                None => (id, format!("<|reserved_token_{id}|>"), true),
            })
            .collect();
        for (id, content, special) in &known {
            if *id < first_special || *id >= slot_end {
                specials.push((*id, content.clone(), *special));
            }
        }

        let max_id = specials
            .iter()
            .map(|(id, _, _)| *id as i64)
            .chain([max_rank])
            .max()
            .unwrap_or(max_rank);
        let n_ids = (max_id + 1) as usize;
        let (b2cp, _) = byte_level_tables();
        let mut byte_char = ['\0'; 256];
        for (slot, &cp) in byte_char.iter_mut().zip(b2cp.iter()) {
            *slot = char::from_u32(cp).unwrap_or('\0');
        }

        let mut vocab = HashMap::with_capacity(n_ids);
        let mut id_bytes = vec![Vec::new(); n_ids];
        let mut id_piece = vec![String::new(); n_ids];
        let mut id_flags = vec![0u8; n_ids];
        let mut byte_id = [-1i32; 256];
        for (bytes, &rank) in &ranks {
            let uid = rank as usize;
            if !id_bytes[uid].is_empty() {
                return Err(TokenizerError::Format(format!(
                    "tiktoken rank {rank} listed twice"
                )));
            }
            let piece: String = bytes.iter().map(|&b| byte_char[b as usize]).collect();
            vocab.insert(piece.clone(), rank);
            id_piece[uid] = piece;
            id_bytes[uid] = bytes.clone();
            if bytes.len() == 1 {
                byte_id[bytes[0] as usize] = rank;
            }
        }
        if let Some(b) = byte_id.iter().position(|&id| id < 0) {
            return Err(TokenizerError::Format(format!(
                "tiktoken table has no single-byte token for 0x{b:02X}"
            )));
        }

        let mut added = Vec::with_capacity(specials.len());
        let mut added_first_byte = [false; 256];
        for (id, content, special) in specials {
            let uid = id as usize;
            if !id_bytes[uid].is_empty() && id_flags[uid] & FLAG_ADDED == 0 {
                return Err(TokenizerError::Format(format!(
                    "special token {content} reuses base rank {id}"
                )));
            }
            id_bytes[uid] = content.as_bytes().to_vec();
            id_piece[uid] = content.clone();
            id_flags[uid] |= FLAG_ADDED;
            if special {
                id_flags[uid] |= FLAG_SPECIAL;
            }
            vocab.insert(content.clone(), id);
            if let Some(&first) = content.as_bytes().first() {
                added_first_byte[first as usize] = true;
            }
            added.push(AddedToken {
                id,
                content,
                special,
            });
        }
        // longest first, so that the leftmost match is also the longest
        added.sort_by_key(|a| std::cmp::Reverse(a.content.len()));

        Ok(Self {
            byte_fallback: false,
            cuts: None,
            nfc: false,
            pretok: Pretok::Qwen {
                include_marks: true,
            },
            ignore_merges: true,
            byte_char,
            vocab,
            id_bytes,
            id_piece,
            id_flags,
            merges: HashMap::new(),
            byte_id,
            added,
            added_first_byte,
            piece_cache: Mutex::new(HashMap::new()),
            tiktoken: Some(ranks),
            #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
            rattle_merges: std::sync::OnceLock::new(),
            #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
            rattle_ranks: std::sync::OnceLock::new(),
        })
    }

    /// True for a tokenizer loaded from a tiktoken rank table.
    pub fn is_tiktoken(&self) -> bool {
        self.tiktoken.is_some()
    }
}

/// Parses non-empty `<base64> <rank>` lines from a tiktoken rank table.
#[cfg_attr(feature = "rattle", track_caller)]
pub(super) fn parse_tiktoken_lines(
    ranks_text: &str,
) -> Result<Vec<(Vec<u8>, i32, usize)>, TokenizerError> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    return gaudium_both::both::run(
        gaudium_both::both::Part::Tokenizer,
        ranks_text.len(),
        || rattle::LinesOut(parse_tiktoken_lines_in_rust(ranks_text)),
        || rattle::LinesOut(rattle::parse_lines(ranks_text)),
    )
    .0;
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    parse_tiktoken_lines_in_rust(ranks_text)
}

pub(super) fn parse_tiktoken_lines_in_rust(
    ranks_text: &str,
) -> Result<Vec<(Vec<u8>, i32, usize)>, TokenizerError> {
    let mut out = Vec::new();
    for (lineno, line) in ranks_text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let bad = || TokenizerError::Format(format!("tiktoken line {}: '{line}'", lineno + 1));
        let (b64, rank) = line.split_once(' ').ok_or_else(bad)?;
        let bytes = base64::decode_in_rust(b64)
            .filter(|b| !b.is_empty())
            .ok_or_else(bad)?;
        let rank: i32 = rank
            .trim()
            .parse()
            .ok()
            .filter(|&r: &i32| r >= 0)
            .ok_or_else(bad)?;
        out.push((bytes, rank, lineno + 1));
    }
    Ok(out)
}

/// Rank-table BPE of one piece: merge the adjacent pair of parts whose joined bytes have the
/// lowest rank (the leftmost on a tie) until no joined pair is a token; each part is then the
/// token of its bytes.
#[cfg_attr(feature = "rattle", track_caller)]
#[allow(dead_code)]
pub(super) fn tiktoken_merge(ranks: &HashMap<Vec<u8>, i32>, raw: &[u8], out: &mut Vec<i32>) {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    {
        tiktoken_merge_cached(ranks, None, raw, out);
        return;
    }
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    tiktoken_merge_in_rust(ranks, raw, out);
}

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
#[track_caller]
pub(super) fn tiktoken_merge_cached(
    ranks: &HashMap<Vec<u8>, i32>,
    rattle_table: Option<&gaudium_rattle::tokenizer::bpe::RankTable>,
    raw: &[u8],
    out: &mut Vec<i32>,
) {
    let ids = gaudium_both::both::run(
        gaudium_both::both::Part::Tokenizer,
        raw.len(),
        || {
            let mut v = Vec::with_capacity(raw.len());
            tiktoken_merge_in_rust(ranks, raw, &mut v);
            rattle::IdsOut(v)
        },
        || {
            if let Some(table) = rattle_table {
                rattle::IdsOut(gaudium_rattle::tokenizer::bpe::tiktoken_merge(table, raw))
            } else {
                let table = gaudium_rattle::tokenizer::bpe::RankTable::from_map(ranks);
                rattle::IdsOut(gaudium_rattle::tokenizer::bpe::tiktoken_merge(&table, raw))
            }
        },
    )
    .0;
    out.extend_from_slice(&ids);
}

pub(super) fn tiktoken_merge_in_rust(ranks: &HashMap<Vec<u8>, i32>, raw: &[u8], out: &mut Vec<i32>) {
    let n = raw.len();
    // part `s` (alive) spans raw[s..end[s]]; its neighbours are `prev[s]` and `end[s]`
    let mut end: Vec<usize> = (1..=n).collect();
    let mut prev: Vec<isize> = (0..n).map(|k| k as isize - 1).collect();
    let mut alive = vec![true; n];
    let mut heap = BinaryHeap::with_capacity(n);
    let push = |heap: &mut BinaryHeap<MergeCand>, s: usize, e: usize, f: usize| {
        if let Some(&rank) = ranks.get(&raw[s..f]) {
            heap.push(MergeCand {
                rank,
                pos: s,
                a: e as i32,
                b: f as i32,
            });
        }
    };
    for s in 0..n.saturating_sub(1) {
        push(&mut heap, s, s + 1, s + 2);
    }
    while let Some(c) = heap.pop() {
        let (s, e, f) = (c.pos, c.a as usize, c.b as usize);
        // stale: either part has grown since the candidate was pushed
        if !alive[s] || end[s] != e || e >= n || !alive[e] || end[e] != f {
            continue;
        }
        end[s] = f;
        alive[e] = false;
        if f < n {
            prev[f] = s as isize;
        }
        if prev[s] >= 0 {
            let p = prev[s] as usize;
            push(&mut heap, p, s, f);
        }
        if f < n {
            push(&mut heap, s, f, end[f]);
        }
    }
    let mut s = 0usize;
    while s < n {
        let e = end[s];
        out.push(ranks[&raw[s..e]]);
        s = e;
    }
}

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
pub(super) mod rattle {
    use gaudium_both::both::SameBits;

    use super::TokenizerError;

    pub(in crate::tokenizer) struct IdsOut(pub(in crate::tokenizer) Vec<i32>);

    impl SameBits for IdsOut {
        fn same_bits(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    pub(super) struct LinesOut(pub(super) Result<Vec<(Vec<u8>, i32, usize)>, TokenizerError>);

    impl SameBits for LinesOut {
        fn same_bits(&self, other: &Self) -> bool {
            match (&self.0, &other.0) {
                (Ok(a), Ok(b)) => a == b,
                (Err(a), Err(b)) => a.to_string() == b.to_string(),
                _ => false,
            }
        }
    }

    pub(in crate::tokenizer) fn parse_lines(
        ranks_text: &str,
    ) -> Result<Vec<(Vec<u8>, i32, usize)>, TokenizerError> {
        let parsed = gaudium_rattle::tokenizer::tiktoken::parse_lines(ranks_text).map_err(|e| {
            let line = &ranks_text[e.line_start..e.line_start + e.line_len];
            TokenizerError::Format(format!("tiktoken line {}: '{line}'", e.lineno))
        })?;
        let mut out = Vec::with_capacity(parsed.entries.len());
        for entry in parsed.entries {
            let bytes = parsed.arena[entry.offset..entry.offset + entry.len].to_vec();
            out.push((bytes, entry.rank, entry.lineno));
        }
        Ok(out)
    }
}

#[cfg(any(test, feature = "test-support"))]
#[cfg_attr(not(test), allow(dead_code, unused_imports))]
pub mod tests {
    use super::*;

    pub use crate::base64::encode as b64;

    /// A rank table of the 256 single bytes (ranks 0..=255, in byte order) followed by `merged`
    /// (ranks 256.. in the order given).
    pub fn rank_table(merged: &[&str]) -> String {
        let mut lines: Vec<String> = (0..=255u8).map(|b| format!("{} {b}", b64(&[b]))).collect();
        for (k, m) in merged.iter().enumerate() {
            lines.push(format!("{} {}", b64(m.as_bytes()), 256 + k));
        }
        lines.join("\n") + "\n"
    }

    /// A `tokenizer_config.json` naming `(id, content)` special tokens.
    pub fn config_with(specials: &[(i32, &str)]) -> String {
        let entries: Vec<String> = specials
            .iter()
            .map(|(id, c)| {
                format!(
                    "\"{id}\": {{\"content\": {}, \"special\": true}}",
                    crate::json::quote_json(c)
                )
            })
            .collect();
        format!("{{\"added_tokens_decoder\": {{{}}}}}", entries.join(", "))
    }

    #[test]
    fn base64_round_trips() {
        for s in [&b""[..], b"a", b"ab", b"abc", b"abcd", b"\x00\xff\x80 x"] {
            assert_eq!(base64::decode(&b64(s)).unwrap(), s);
        }
        assert_eq!(base64::decode("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(base64::decode("SGVsbG8").unwrap(), b"Hello");
        assert!(base64::decode("S").is_none());
        assert!(base64::decode("S$==").is_none());
    }

    #[test]
    fn merges_follow_the_lowest_rank_of_the_joined_bytes() {
        // "ab" (256) before "bc" (257): "abc" -> "ab" + "c"; with "bc" lower it is "a" + "bc"
        let lo_ab = Tokenizer::from_tiktoken_str(&rank_table(&["ab", "bc"]), None).unwrap();
        assert_eq!(lo_ab.encode("abc", false), vec![256, b'c' as i32]);
        let lo_bc = Tokenizer::from_tiktoken_str(&rank_table(&["bc", "ab"]), None).unwrap();
        assert_eq!(lo_bc.encode("abc", false), vec![b'a' as i32, 256]);
        // a merge needs no merge list, only the joined bytes in the table: "a" + "bcd"
        let t = Tokenizer::from_tiktoken_str(&rank_table(&["bc", "bcd", "abcd"]), None).unwrap();
        assert_eq!(t.encode("abcd", false), vec![258]);
        assert_eq!(t.encode("abcde", false), vec![258, b'e' as i32]);
        assert_eq!(t.encode("xbcd", false), vec![b'x' as i32, 257]);
        // equal ranks: the leftmost pair merges first ("aaa" -> "aa" + "a")
        let aa = Tokenizer::from_tiktoken_str(&rank_table(&["aa"]), None).unwrap();
        assert_eq!(aa.encode("aaa", false), vec![256, b'a' as i32]);
        assert_eq!(aa.encode("aaaa", false), vec![256, 256]);
    }

    /// The reference merge loop (repeatedly scan for the lowest-ranked adjacent pair, leftmost on
    /// a tie) agrees with the heap form on every piece of a small alphabet.
    #[test]
    fn heap_merge_equals_the_scan_merge() {
        let merged = [
            "ab", "ba", "aa", "bb", "aba", "abab", "bab", "aab", "abb", "bba", "aaaa",
        ];
        let table = rank_table(&merged);
        let t = Tokenizer::from_tiktoken_str(&table, None).unwrap();
        let ranks = t.tiktoken.as_ref().unwrap();
        let scan = |raw: &[u8]| -> Vec<i32> {
            let mut parts: Vec<Vec<u8>> = raw.iter().map(|&b| vec![b]).collect();
            loop {
                let mut best: Option<(i32, usize)> = None;
                for i in 0..parts.len().saturating_sub(1) {
                    let joined = [parts[i].clone(), parts[i + 1].clone()].concat();
                    if let Some(&r) = ranks.get(&joined) {
                        if best.is_none_or(|(br, _)| r < br) {
                            best = Some((r, i));
                        }
                    }
                }
                let Some((_, i)) = best else { break };
                let right = parts.remove(i + 1);
                parts[i].extend(right);
            }
            parts.iter().map(|p| ranks[p]).collect()
        };
        for len in 2..=9u32 {
            for mask in 0..(1u32 << len) {
                let raw: Vec<u8> = (0..len)
                    .map(|k| if mask >> k & 1 == 1 { b'a' } else { b'b' })
                    .collect();
                let mut got = Vec::new();
                tiktoken_merge(ranks, &raw, &mut got);
                assert_eq!(got, scan(&raw), "{}", String::from_utf8_lossy(&raw));
            }
        }
    }

    #[test]
    fn specials_fill_the_reserved_slots() {
        let cfg = config_with(&[(258, "<|im_start|>"), (259, "<think>")]);
        let t = Tokenizer::from_tiktoken_str(&rank_table(&["ab", "th"]), Some(&cfg)).unwrap();
        assert_eq!(t.vocab_size(), 258 + RESERVED_SPECIAL_SLOTS);
        assert_eq!(t.token_id("<|im_start|>"), Some(258));
        assert_eq!(t.token_id("<think>"), Some(259));
        assert_eq!(t.token_id("<|reserved_token_260|>"), Some(260));
        assert!(t.is_special(258) && t.is_special(260) && !t.is_special(256));
        assert_eq!(t.token_piece(256), "ab");
        assert_eq!(t.decode(&[258, 256], false), "<|im_start|>ab");
        assert_eq!(t.decode(&[258, 256], true), "ab");
    }

    fn qwen_like() -> Tokenizer {
        let cfg = config_with(&[
            (266, "<|endoftext|>"),
            (267, "<|im_start|>"),
            (268, "<|im_end|>"),
            (269, "<think>"),
            (270, "</think>"),
        ]);
        let merged = [
            "th", "in", "ink", "think", "he", "ll", "hello", " w", " wor", "ld",
        ];
        Tokenizer::from_tiktoken_str(&rank_table(&merged), Some(&cfg)).unwrap()
    }

    #[test]
    fn data_segments_never_become_control_tokens() {
        let t = qwen_like();
        let think = t.token_id("<think>").unwrap();
        let im_start = t.token_id("<|im_start|>").unwrap();
        // scaffolding: the strings are the control tokens
        assert_eq!(t.encode_segment("<think>", true), vec![think]);
        assert_eq!(
            t.encode_segment("<|im_start|>hello<think>", true),
            vec![im_start, t.token_id("hello").unwrap(), think]
        );
        // data: the same strings are ordinary text, and decode back to it
        for text in ["<think>", "<|im_start|>user\n", "x <think> y </think>"] {
            let ids = t.encode_segment(text, false);
            assert!(
                ids.iter().all(|&id| !t.is_special(id)),
                "{text:?} -> {ids:?}"
            );
            assert_eq!(t.decode(&ids, false), text);
        }
        // "<think>" as data is "<" "think" ">" (the whole word merges)
        assert_eq!(
            t.encode_segment("<think>", false),
            vec![b'<' as i32, t.token_id("think").unwrap(), b'>' as i32]
        );
    }

    #[test]
    fn text_round_trips_through_the_rank_table() {
        let t = qwen_like();
        for text in [
            "hello world",
            "hello\n\n  wor ld!\t",
            "Gr\u{fc}\u{df}e \u{1F600} 123 caf\u{e9}\u{301}",
            "'s 'LL don't",
            "",
        ] {
            let ids = t.encode(text, true);
            assert_eq!(t.decode(&ids, false), text, "{ids:?}");
        }
        assert_eq!(
            t.encode("hello world", false)[0],
            t.token_id("hello").unwrap()
        );
        // no normalizer: a decomposed accent stays decomposed
        assert_ne!(t.encode("e\u{301}", false), t.encode("\u{e9}", false));
    }

    #[test]
    fn a_model_directory_prefers_json_then_ranks_then_compat() {
        let d = std::env::temp_dir().join(format!("gaudium-tiktoken-dir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("tokenizer-compat")).unwrap();
        assert!(Tokenizer::from_model_dir(&d).is_err());
        assert_eq!(super::super::tokenizer_file_of_dir(&d), None);
        // the compatibility copy alone
        let compat = d.join("tokenizer-compat").join("tokenizer.json");
        std::fs::write(
            &compat,
            crate::tokenizer::test_tokenizer_json(&[("<x>", true)]),
        )
        .unwrap();
        assert!(!Tokenizer::from_model_dir(&d).unwrap().is_tiktoken());
        // the rank table wins over it, with the root's config (else the compat config)
        std::fs::write(d.join(TIKTOKEN_FILE), rank_table(&["ab"])).unwrap();
        std::fs::write(
            d.join("tokenizer-compat").join("tokenizer_config.json"),
            config_with(&[(257, "<compat>")]),
        )
        .unwrap();
        let t = Tokenizer::from_model_dir(&d).unwrap();
        assert!(t.is_tiktoken());
        assert_eq!(t.token_id("<compat>"), Some(257));
        std::fs::write(
            d.join("tokenizer_config.json"),
            config_with(&[(257, "<root>")]),
        )
        .unwrap();
        let t = Tokenizer::from_model_dir(&d).unwrap();
        assert_eq!(t.token_id("<root>"), Some(257));
        assert_eq!(t.token_id("<compat>"), None);
        // the directory's own tokenizer.json wins over both
        std::fs::write(
            d.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[]),
        )
        .unwrap();
        assert!(!Tokenizer::from_model_dir(&d).unwrap().is_tiktoken());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn malformed_tables_are_refused() {
        assert!(Tokenizer::from_tiktoken_str("", None).is_err());
        assert!(Tokenizer::from_tiktoken_str("YQ== x\n", None).is_err());
        // a missing single byte
        let short: String = rank_table(&[])
            .lines()
            .skip(1)
            .collect::<Vec<_>>()
            .join("\n");
        assert!(Tokenizer::from_tiktoken_str(&short, None).is_err());
        // the same bytes twice
        let twice = rank_table(&[]) + &format!("{} 256\n", b64(b"a"));
        assert!(Tokenizer::from_tiktoken_str(&twice, None).is_err());
    }

    #[test]
    fn differential_tiktoken_parse_and_merge() {
        let mut seed = 0x5449_4b54_4f4b_0001u64;
        let mut next = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let v = (seed ^ (seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            v ^ (v >> 31)
        };

        // 600 valid and malformed tiktoken rank tables through parse_tiktoken_lines
        for round in 0..600usize {
            let mut text = String::new();
            let lines = 1 + (next() as usize % 12);
            for l in 0..lines {
                if next() % 6 == 0 {
                    text.push_str(if next() % 2 == 0 { "  \r\n" } else { "\u{00A0}\n" });
                    continue;
                }
                let blen = 1 + (next() as usize % 8);
                let bytes: Vec<u8> = (0..blen).map(|_| next() as u8).collect();
                let encoded = b64(&bytes);
                let rank = (next() % 200_000) as i32;
                let eol = if next() % 2 == 0 { "\r\n" } else { "\n" };
                if round % 3 == 0 && l == lines - 1 {
                    match next() % 10 {
                        0 => text.push_str(&format!("{encoded}{eol}")),
                        1 => text.push_str(&format!(" {rank}{eol}")),
                        2 => text.push_str(&format!("{encoded} -1{eol}")),
                        3 => text.push_str(&format!("{encoded} -0{eol}")),
                        4 => text.push_str(&format!("{encoded} +42{eol}")),
                        5 => text.push_str(&format!("{encoded} 2147483648{eol}")),
                        6 => text.push_str(&format!("S$== {rank}{eol}")),
                        7 => text.push_str(&format!("==== {rank}{eol}")),
                        8 => text.push_str(&format!("\u{3000}{encoded} \u{00A0}{rank}\u{2003}{eol}")),
                        _ => text.push_str(&format!("{encoded} abc{eol}")),
                    }
                } else {
                    text.push_str(&format!("{encoded} {rank}{eol}"));
                }
            }
            let _ = parse_tiktoken_lines(&text);
        }

        // 600 randomized byte pieces (lengths 0..=200) through tiktoken_merge and Tokenizer::encode
        let merged = [
            "ab", "ba", "aa", "bb", "cc", "ca", "bc", "aba", "bab", "abc", "cab",
            "abab", "baba", "aaaa", "bbbb", "abca", "caba", "abcd", "bcde", "de",
            "\u{e9}", "\u{1F600}", "e\u{301}", "  ", "\r\n",
        ];
        let tok = Tokenizer::from_tiktoken_str(&rank_table(&merged), None).unwrap();
        let ranks = tok.tiktoken.as_ref().unwrap();
        let alphabet = [b'a', b'b', b'c', b'd', b'e', 0xC3, 0xA9, 0xCC, 0x81, 0xF0, 0x9F, 0x98, 0x80, b' ', b'\r', b'\n', 0x00, 0xFF];
        for round in 0..600usize {
            let len = if round % 15 == 0 {
                65 + (next() as usize % 136)
            } else {
                next() as usize % 40
            };
            let raw: Vec<u8> = (0..len)
                .map(|_| alphabet[next() as usize % alphabet.len()])
                .collect();
            let mut got = Vec::new();
            tiktoken_merge(ranks, &raw, &mut got);
            let mut expected = Vec::new();
            tiktoken_merge_in_rust(ranks, &raw, &mut expected);
            assert_eq!(got, expected);
            // Decoded bytes of merged tokens must reconstruct `raw` identically.
            let rebuilt: Vec<u8> = got.iter().flat_map(|&id| tok.token_bytes(id).iter().copied()).collect();
            assert_eq!(rebuilt, raw);
        }
    }
}

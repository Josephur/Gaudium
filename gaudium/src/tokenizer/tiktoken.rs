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
use crate::json::{parse_json, JsonValue};

/// Special-token slots after the base table (the reference tokenizer's
/// `num_reserved_special_tokens`).
pub const RESERVED_SPECIAL_SLOTS: usize = 276;

/// The rank file's name in a model directory.
pub const TIKTOKEN_FILE: &str = "tiktoken.model";

/// Standard base64 (with or without `=` padding) to bytes.
fn base64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => (c - b'A') as u32,
            b'a'..=b'z' => (c - b'a' + 26) as u32,
            b'0'..=b'9' => (c - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    }
    let b = s.trim_end_matches('=').as_bytes();
    if b.len() % 4 == 1 {
        return None;
    }
    let mut out = Vec::with_capacity(b.len() * 3 / 4);
    for chunk in b.chunks(4) {
        let mut acc = 0u32;
        for (k, &c) in chunk.iter().enumerate() {
            acc |= val(c)? << (18 - 6 * k);
        }
        out.push((acc >> 16) as u8);
        if chunk.len() > 2 {
            out.push((acc >> 8) as u8);
        }
        if chunk.len() > 3 {
            out.push(acc as u8);
        }
    }
    Some(out)
}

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
pub(crate) fn config_of_dir(dir: &Path) -> Option<(&'static str, String)> {
    ["tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"]
        .into_iter()
        .find_map(|name| std::fs::read_to_string(dir.join(name)).ok().map(|s| (name, s)))
}

/// The lowest id of the tokens a model directory's `tokenizer_config.json` adds to its words
/// (none without the file or without any).
pub(crate) fn first_added_token(dir: &Path) -> Option<u32> {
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
        let mut ranks: HashMap<Vec<u8>, i32> = HashMap::new();
        let mut max_rank: i64 = -1;
        for (lineno, line) in ranks_text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let bad = || TokenizerError::Format(format!("tiktoken line {}: '{line}'", lineno + 1));
            let (b64, rank) = line.split_once(' ').ok_or_else(bad)?;
            let bytes = base64_decode(b64)
                .filter(|b| !b.is_empty())
                .ok_or_else(bad)?;
            let rank: i32 = rank
                .trim()
                .parse()
                .ok()
                .filter(|&r: &i32| r >= 0)
                .ok_or_else(bad)?;
            if ranks.insert(bytes, rank).is_some() {
                return Err(TokenizerError::Format(format!(
                    "tiktoken line {}: token bytes listed twice",
                    lineno + 1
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
        })
    }

    /// True for a tokenizer loaded from a tiktoken rank table.
    pub fn is_tiktoken(&self) -> bool {
        self.tiktoken.is_some()
    }
}

/// Rank-table BPE of one piece: merge the adjacent pair of parts whose joined bytes have the
/// lowest rank (the leftmost on a tie) until no joined pair is a token; each part is then the
/// token of its bytes.
pub(super) fn tiktoken_merge(ranks: &HashMap<Vec<u8>, i32>, raw: &[u8], out: &mut Vec<i32>) {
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

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// base64 of `bytes` (test helper for writing rank tables).
    pub(crate) fn b64(bytes: &[u8]) -> String {
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut o = String::new();
        for chunk in bytes.chunks(3) {
            let v = (chunk[0] as u32) << 16
                | (*chunk.get(1).unwrap_or(&0) as u32) << 8
                | *chunk.get(2).unwrap_or(&0) as u32;
            for k in 0..4 {
                if k <= chunk.len() {
                    o.push(A[(v >> (18 - 6 * k) & 63) as usize] as char);
                } else {
                    o.push('=');
                }
            }
        }
        o
    }

    /// A rank table of the 256 single bytes (ranks 0..=255, in byte order) followed by `merged`
    /// (ranks 256.. in the order given).
    pub(crate) fn rank_table(merged: &[&str]) -> String {
        let mut lines: Vec<String> = (0..=255u8).map(|b| format!("{} {b}", b64(&[b]))).collect();
        for (k, m) in merged.iter().enumerate() {
            lines.push(format!("{} {}", b64(m.as_bytes()), 256 + k));
        }
        lines.join("\n") + "\n"
    }

    /// A `tokenizer_config.json` naming `(id, content)` special tokens.
    pub(crate) fn config_with(specials: &[(i32, &str)]) -> String {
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
            assert_eq!(base64_decode(&b64(s)).unwrap(), s);
        }
        assert_eq!(base64_decode("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(base64_decode("SGVsbG8").unwrap(), b"Hello");
        assert!(base64_decode("S").is_none());
        assert!(base64_decode("S$==").is_none());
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
}

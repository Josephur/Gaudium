//! The tokenizer of a GGUF file's metadata: the same tables `tokenizer.json` gives, read straight
//! from the file's mapping (each token text is copied once into each table that keeps it; no
//! intermediate list or JSON text is made).
//!
//! Format facts (GGUF specification, read for facts only):
//! - `tokenizer.ggml.model`: the tokenizer model; `gpt2` is byte-level BPE (tokens are written in
//!   the byte-to-character alphabet, merges as `"left right"` strings in rank order);
//! - `tokenizer.ggml.pre`: the name of the pre-tokenizer the converter recognized from the
//!   original tokenizer: `inkling2` (the letter-case pattern, with whole-word vocabulary lookups
//!   before merging), `qwen2` (the Qwen2 pattern) and `qwen35` (the Qwen3.5 pattern, letters with
//!   their marks);
//! - `tokenizer.ggml.token_type`, one per token: 1 normal, 2 unknown, 3 control, 4 user defined,
//!   5 unused, 6 byte. Control tokens are the original's special added tokens, user-defined ones
//!   its other added tokens; their text is stored as written, not in the byte alphabet.
//!
//! A model or pre-tokenizer name not listed here, or a token type a byte-level vocabulary does
//! not use, is refused: the split of a text would otherwise be a guess.

use super::*;
use crate::decisions as v;
use crate::decisions::MtTokKind;

/// What is read here of a GGUF file's metadata. The reader of the file lies in a crate above this one.
pub trait GgufMeta {
    fn text(&self, key: &str) -> Option<&str>;
    /// The length and the entries of a list of strings, `None` for anything else.
    fn byte_strings(&self, key: &str) -> Option<(u64, impl Iterator<Item = &[u8]>)>;
    /// The length of a list, and its entry at a place as a whole number.
    fn numbers(&self, key: &str) -> Option<(u64, impl Fn(u64) -> Option<i64>)>;
    /// The length of a list and its strings, `None` for one that is not UTF-8; no strings of a list of anything else.
    fn strings(&self, key: &str) -> Option<(u64, impl Iterator<Item = Option<&str>>)>;
}

/// Largest vocabulary accepted from a file (ids are 32-bit; real vocabularies are far smaller).
pub const MAX_GGUF_VOCAB: u64 = 1 << 24;

/// The pre-tokenizer and whole-word lookup of a `tokenizer.ggml.pre` name.
fn pretok_of(pre: &str) -> Option<(Pretok, bool)> {
    match pre {
        "inkling2" => Some((Pretok::LetterCase, true)),
        "qwen2" => Some((
            Pretok::Qwen {
                include_marks: false,
            },
            false,
        )),
        "qwen35" => Some((
            Pretok::Qwen {
                include_marks: true,
            },
            false,
        )),
        _ => None,
    }
}

/// The kind of a GGUF token type (`None`: a type a byte-level vocabulary does not use).
fn kind_of(token_type: i64) -> Option<MtTokKind> {
    match token_type {
        1 => Some(MtTokKind::MtTokNormal),
        3 => Some(MtTokKind::MtTokControl),
        4 => Some(MtTokKind::MtTokUser),
        5 => Some(MtTokKind::MtTokUnused),
        _ => None,
    }
}

fn fmt_err(msg: impl Into<String>) -> TokenizerError {
    TokenizerError::Format(msg.into())
}

impl Tokenizer {
    /// Builds the tokenizer a GGUF file's `tokenizer.ggml.*` metadata describes.
    pub fn from_gguf(g: &impl GgufMeta) -> Result<Self, TokenizerError> {
        let model = g
            .text("tokenizer.ggml.model")
            .ok_or_else(|| fmt_err("missing tokenizer.ggml.model"))?;
        if model != "gpt2" {
            return Err(fmt_err(format!(
                "unsupported tokenizer.ggml.model '{model}' (only byte-level BPE, 'gpt2', is read)"
            )));
        }
        let pre = g.text("tokenizer.ggml.pre").unwrap_or("");
        let (pretok, ignore_merges) = pretok_of(pre).ok_or_else(|| {
            fmt_err(format!(
                "unsupported tokenizer.ggml.pre '{pre}' (known: inkling2, qwen2, qwen35)"
            ))
        })?;
        let (n_tokens, tokens) = g
            .byte_strings("tokenizer.ggml.tokens")
            .ok_or_else(|| fmt_err("missing tokenizer.ggml.tokens (a list of strings)"))?;
        let (n_types, type_at) = g
            .numbers("tokenizer.ggml.token_type")
            .ok_or_else(|| fmt_err("missing tokenizer.ggml.token_type"))?;
        if !v::mt_vocab_ok(n_tokens, n_types, MAX_GGUF_VOCAB) {
            return Err(fmt_err(format!(
                "{n_tokens} tokens with {n_types} token types (one per token, 1 to {MAX_GGUF_VOCAB} tokens)"
            )));
        }
        let (n_merges, merges) = g
            .strings("tokenizer.ggml.merges")
            .ok_or_else(|| fmt_err("missing tokenizer.ggml.merges"))?;

        let n_ids = n_tokens as usize;
        let mut vocab: HashMap<String, i32> = HashMap::with_capacity(n_ids);
        let mut id_bytes = vec![Vec::new(); n_ids];
        let mut id_piece = vec![String::new(); n_ids];
        let mut id_flags = vec![0u8; n_ids];
        let mut byte_id = [-1i32; 256];
        let mut added = Vec::new();
        let mut added_first_byte = [false; 256];
        let (b2cp, cp2b) = byte_level_tables();

        for (k, raw) in tokens.enumerate() {
            let id = k as i32;
            let ty = type_at(k as u64).unwrap_or(-1);
            let kind = kind_of(ty).ok_or_else(|| {
                fmt_err(format!(
                    "token {k} has type {ty}, which a byte-level vocabulary does not use"
                ))
            })?;
            let piece =
                std::str::from_utf8(raw).map_err(|_| fmt_err(format!("token {k} is not UTF-8")))?;
            if v::mt_tok_added(kind) {
                id_bytes[k] = raw.to_vec();
                id_flags[k] |= FLAG_ADDED;
                let special = v::mt_tok_special(kind);
                if special {
                    id_flags[k] |= FLAG_SPECIAL;
                }
                if let Some(&first) = raw.first() {
                    added_first_byte[first as usize] = true;
                }
                added.push(AddedToken {
                    id,
                    content: piece.to_string(),
                    special,
                });
            } else {
                let mut bytes = Vec::with_capacity(piece.len());
                for ch in piece.chars() {
                    match cp2b.get(&(ch as u32)) {
                        Some(&b) => bytes.push(b),
                        None => {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
                if v::mt_tok_encodable(kind) && bytes.len() == 1 && piece.chars().count() == 1 {
                    byte_id[bytes[0] as usize] = id;
                }
                id_bytes[k] = bytes;
            }
            if v::mt_tok_encodable(kind) {
                vocab.insert(piece.to_string(), id);
            }
            id_piece[k] = piece.to_string();
        }
        // longest first, so the leftmost-longest added token wins
        added.sort_by_key(|a| std::cmp::Reverse(a.content.len()));

        let mut merge_map = HashMap::with_capacity(n_merges as usize);
        let mut joined = String::new();
        for (rank, entry) in merges.enumerate() {
            let Some(s) = entry else { continue };
            let Some(sp) = s.find(' ') else { continue };
            let (left, right) = (&s[..sp], &s[sp + 1..]);
            let (Some(&a), Some(&b)) = (vocab.get(left), vocab.get(right)) else {
                continue;
            };
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            if let Some(&ab) = vocab.get(&joined) {
                merge_map.insert(pair_key(a, b), (rank as i32, ab));
            }
        }

        for (b, &id) in byte_id.iter().enumerate() {
            if id < 0 {
                return Err(fmt_err(format!(
                    "byte-level vocabulary has no single-byte token for 0x{b:02X}"
                )));
            }
        }
        let mut byte_char = ['\0'; 256];
        for (slot, &cp) in byte_char.iter_mut().zip(b2cp.iter()) {
            *slot = char::from_u32(cp).unwrap_or('\0');
        }
        Ok(Self {
            byte_fallback: false,
            cuts: None,
            // the Qwen families' tokenizer.json names an NFC normalizer, which a GGUF file does not
            // carry; the letter-case family has none
            nfc: matches!(pretok, Pretok::Qwen { .. }),
            pretok,
            ignore_merges,
            byte_char,
            vocab,
            id_bytes,
            id_piece,
            id_flags,
            merges: merge_map,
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
}

#[cfg(any(test, feature = "test-support"))]
impl Tokenizer {
    /// The pre-tokenizer's name, whether merges are ignored, the merges and the token of each byte.
    #[allow(clippy::type_complexity)]
    pub fn tables_for_tests(&self) -> (String, bool, &HashMap<u64, (i32, i32)>, &[i32; 256]) {
        (format!("{:?}", self.pretok), self.ignore_merges, &self.merges, &self.byte_id)
    }
}

/// The character of each byte in the alphabet of byte-level tokens.
#[cfg(any(test, feature = "test-support"))]
pub fn byte_alphabet_for_tests() -> [u32; 256] {
    byte_level_tables().0
}

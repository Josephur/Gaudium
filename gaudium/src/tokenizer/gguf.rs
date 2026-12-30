//! The metadata of a GGUF file, as `gaudium_text::tokenizer::gguf` reads a tokenizer from it.

use crate::gguf::{Gguf, ValueType};
pub use gaudium_text::tokenizer::gguf::*;

impl GgufMeta for Gguf {
    fn text(&self, key: &str) -> Option<&str> {
        self.get_str(key)
    }

    fn byte_strings(&self, key: &str) -> Option<(u64, impl Iterator<Item = &[u8]>)> {
        let list = self.kv(key)?.as_array().filter(|a| a.elem_type() == ValueType::Str)?;
        Some((list.len(), list.byte_strings()))
    }

    fn numbers(&self, key: &str) -> Option<(u64, impl Fn(u64) -> Option<i64>)> {
        let list = self.kv(key)?.as_array()?;
        Some((list.len(), move |k| list.get(k)?.as_i64()))
    }

    fn strings(&self, key: &str) -> Option<(u64, impl Iterator<Item = Option<&str>>)> {
        let list = self.kv(key)?.as_array()?;
        Some((list.len(), list.strings()))
    }
}

/// Test support: a minimal GGUF metadata writer (no tensors) and a tiny byte-level vocabulary.
#[cfg(test)]
pub(crate) mod test_gguf {
    use std::path::Path;

    /// A metadata value.
    pub enum Kv {
        U32(u32),
        I32(i32),
        F32(f32),
        Str(String),
        StrArr(Vec<String>),
        I32Arr(Vec<i32>),
    }

    fn put_str(out: &mut Vec<u8>, s: &[u8]) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s);
    }

    /// Writes a GGUF v3 file holding `kvs` and no tensors.
    pub fn write_gguf(path: &Path, kvs: &[(String, Kv)]) {
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, val) in kvs {
            put_str(&mut out, k.as_bytes());
            let (t, body): (u32, Vec<u8>) = match val {
                Kv::U32(x) => (4, x.to_le_bytes().to_vec()),
                Kv::I32(x) => (5, x.to_le_bytes().to_vec()),
                Kv::F32(x) => (6, x.to_le_bytes().to_vec()),
                Kv::Str(s) => {
                    let mut b = Vec::new();
                    put_str(&mut b, s.as_bytes());
                    (8, b)
                }
                Kv::StrArr(items) => {
                    let mut b = 8u32.to_le_bytes().to_vec();
                    b.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in items {
                        put_str(&mut b, s.as_bytes());
                    }
                    (9, b)
                }
                Kv::I32Arr(items) => {
                    let mut b = 5u32.to_le_bytes().to_vec();
                    b.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for x in items {
                        b.extend_from_slice(&x.to_le_bytes());
                    }
                    (9, b)
                }
            };
            out.extend_from_slice(&t.to_le_bytes());
            out.extend_from_slice(&body);
        }
        std::fs::write(path, out).unwrap();
    }

    /// The 256 byte tokens (ids 0..=255, in the byte alphabet), then `extra` normal tokens, then
    /// the `control` tokens: the `tokens` and `token_type` arrays.
    pub fn tiny_vocab(extra: &[&str], control: &[&str]) -> (Vec<String>, Vec<i32>) {
        let b2cp = super::byte_alphabet_for_tests();
        let mut toks: Vec<String> = b2cp
            .iter()
            .map(|&cp| char::from_u32(cp).unwrap().to_string())
            .collect();
        toks.extend(extra.iter().map(|s| s.to_string()));
        let mut types = vec![1i32; toks.len()];
        toks.extend(control.iter().map(|s| s.to_string()));
        types.resize(toks.len(), 3);
        (toks, types)
    }
}

#[cfg(test)]
mod tests {
    use super::test_gguf::{tiny_vocab, write_gguf, Kv};
    use super::*;
    use crate::tokenizer::{Tokenizer, LETTER_CASE_PATTERN};
    use crate::decisions::{self as v, MtTokKind};
    use std::path::PathBuf;

    fn file(tag: &str, kvs: &[(String, Kv)]) -> (PathBuf, Gguf) {
        let p =
            std::env::temp_dir().join(format!("gaudium-tokgguf-{tag}-{}.gguf", std::process::id()));
        write_gguf(&p, kvs);
        let g = Gguf::open(&p).unwrap();
        (p, g)
    }

    fn vocab_kvs(
        pre: &str,
        extra: &[&str],
        merges: &[&str],
        types: Option<Vec<i32>>,
    ) -> Vec<(String, Kv)> {
        let (toks, t) = tiny_vocab(extra, &["<|ctl|>"]);
        vec![
            ("tokenizer.ggml.model".to_string(), Kv::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Kv::Str(pre.into())),
            ("tokenizer.ggml.tokens".into(), Kv::StrArr(toks)),
            (
                "tokenizer.ggml.token_type".into(),
                Kv::I32Arr(types.unwrap_or(t)),
            ),
            (
                "tokenizer.ggml.merges".into(),
                Kv::StrArr(merges.iter().map(|s| s.to_string()).collect()),
            ),
        ]
    }

    /// The tokenizer.json of the same vocabulary.
    fn json_of(extra: &[&str], merges: &[&str], pattern: &str, ignore_merges: bool) -> Tokenizer {
        let (toks, _) = tiny_vocab(extra, &[]);
        let vocab: Vec<String> = toks
            .iter()
            .enumerate()
            .map(|(i, t)| format!("{}: {i}", crate::json::quote_json(t)))
            .collect();
        let merges: Vec<String> = merges.iter().map(|m| crate::json::quote_json(m)).collect();
        let json = format!(
            r#"{{"model": {{"type": "BPE", "ignore_merges": {ignore_merges}, "vocab": {{{}}}, "merges": [{}]}},
                "added_tokens": [{{"id": {}, "content": "<|ctl|>", "special": true}}],
                "pre_tokenizer": {{"type": "Sequence", "pretokenizers": [{{"type": "Split", "pattern": {{"Regex": {}}}}}]}}}}"#,
            vocab.join(", "),
            merges.join(", "),
            toks.len(),
            crate::json::quote_json(pattern)
        );
        Tokenizer::from_json_str(&json).unwrap()
    }

    #[test]
    fn gguf_and_json_forms_of_one_vocabulary_agree() {
        // "ab" and "abc" by merges; with whole-word lookups "abc" is one token without them
        let extra = ["ab", "abc", "\u{120}x"];
        let merges = ["a b", "ab c", "\u{120} x"];
        let texts = ["abc ab xabc", "<|ctl|>abc<|ctl|> x", "Abc\nabcABC 123"];
        for (pre, pattern, ignore) in [
            ("inkling2", LETTER_CASE_PATTERN, true),
            (
                "qwen2",
                "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
                false,
            ),
        ] {
            let (p, g) = file(pre, &vocab_kvs(pre, &extra, &merges, None));
            let tg = Tokenizer::from_gguf(&g).unwrap();
            let tj = json_of(&extra, &merges, pattern, ignore);
            let (g_tables, j_tables) = (tg.tables_for_tests(), tj.tables_for_tests());
            assert_eq!((g_tables.0, g_tables.1), (j_tables.0, j_tables.1), "{pre}");
            assert_eq!(tg.vocab_size(), tj.vocab_size());
            for t in texts {
                assert_eq!(tg.encode(t, true), tj.encode(t, true), "{pre} {t:?}");
                let ids = tg.encode(t, true);
                assert_eq!(tg.decode(&ids, false), t);
                assert_eq!(tg.decode(&ids, true), tj.decode(&ids, true));
            }
            let ctl = tg.token_id("<|ctl|>").unwrap();
            assert!(tg.is_special(ctl) && tg.is_added(ctl));
            assert!(!tg.is_added(256));
            let _ = std::fs::remove_file(p);
        }
    }

    #[test]
    fn unused_entries_decode_but_never_encode() {
        let (toks, mut types) = tiny_vocab(&["ab"], &[]);
        types[256] = 5;
        let kvs = vec![
            ("tokenizer.ggml.model".to_string(), Kv::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Kv::Str("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Kv::StrArr(toks)),
            ("tokenizer.ggml.token_type".into(), Kv::I32Arr(types)),
            (
                "tokenizer.ggml.merges".into(),
                Kv::StrArr(vec!["a b".into()]),
            ),
        ];
        // today's rule (pinned here, not sealed: it follows the tokenizer a file was written for)
        assert!(!v::mt_tok_encodable(MtTokKind::MtTokUnused));
        let (p, g) = file("unused", &kvs);
        let t = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(t.encode("ab", false), vec![b'a' as i32, b'b' as i32]);
        assert_eq!(t.decode(&[256], false), "ab");
        let _ = std::fs::remove_file(p);
    }

    #[test]
    fn unknown_names_and_types_are_refused() {
        let check = |tag: &str, kvs: Vec<(String, Kv)>, want: &str| {
            let (p, g) = file(tag, &kvs);
            let e = Tokenizer::from_gguf(&g).err().expect("refused").to_string();
            assert!(e.contains(want), "{tag}: {e}");
            let _ = std::fs::remove_file(p);
        };
        let mut kvs = vocab_kvs("qwen2", &[], &[], None);
        kvs[0].1 = Kv::Str("unigram".into());
        check("model", kvs, "tokenizer.ggml.model 'unigram'");
        check(
            "pre",
            vocab_kvs("gpt-9", &[], &[], None),
            "tokenizer.ggml.pre 'gpt-9'",
        );
        let (_, mut types) = tiny_vocab(&[], &["<|ctl|>"]);
        types[3] = 6;
        check(
            "type",
            vocab_kvs("qwen2", &[], &[], Some(types)),
            "token 3 has type 6",
        );
        check(
            "count",
            vocab_kvs("qwen2", &[], &[], Some(vec![1; 10])),
            "257 tokens with 10 token types",
        );
        // every byte needs its own token
        let (mut toks, types) = tiny_vocab(&[], &["<|ctl|>"]);
        toks[0] = "zz".into();
        let mut kvs = vocab_kvs("qwen2", &[], &[], Some(types));
        kvs[2].1 = Kv::StrArr(toks);
        check("bytes", kvs, "0x00");
    }

    /// Set `GAUDIUM_INKLING2_GGUF` to an Inkling 2 GGUF file and `GAUDIUM_INKLING2_DIR` to the
    /// publisher's checkpoint directory of the same model (its `tokenizer.json`).
    #[test]
    #[ignore = "needs GAUDIUM_INKLING2_GGUF and GAUDIUM_INKLING2_DIR"]
    fn inkling2_gguf_tokenizer_matches_the_checkpoint() {
        use crate::json::{parse_json, JsonValue};
        let gguf = std::env::var("GAUDIUM_INKLING2_GGUF").expect("GAUDIUM_INKLING2_GGUF");
        let dir = std::env::var("GAUDIUM_INKLING2_DIR").expect("GAUDIUM_INKLING2_DIR");
        let t0 = std::time::Instant::now();
        let g = Gguf::open(&gguf).unwrap();
        let t1 = std::time::Instant::now();
        let tg = Tokenizer::from_gguf(&g).unwrap();
        let t2 = std::time::Instant::now();
        let tj = Tokenizer::from_model_dir(std::path::Path::new(&dir)).unwrap();
        let t3 = std::time::Instant::now();
        eprintln!(
            "open {:?}, tokenizer from GGUF {:?}, from tokenizer.json {:?}",
            t1 - t0,
            t2 - t1,
            t3 - t2
        );
        let (g_tables, j_tables) = (tg.tables_for_tests(), tj.tables_for_tests());
        assert!(g_tables.1 && g_tables.0 == "LetterCase");
        assert_eq!(tg.vocab_size(), tj.vocab_size());
        assert_eq!(g_tables.2.len(), j_tables.2.len());
        assert_eq!(g_tables.2, j_tables.2);
        assert_eq!(g_tables.3, j_tables.3);
        for id in 0..tg.vocab_size() as i32 {
            assert_eq!(tg.token_bytes(id), tj.token_bytes(id), "{id}");
            assert_eq!(tg.token_piece(id), tj.token_piece(id), "{id}");
            assert_eq!(tg.is_special(id), tj.is_special(id), "{id}");
            assert_eq!(tg.is_added(id), tj.is_added(id), "{id}");
        }
        let cases = parse_json(include_str!(
            "../../text/tests/data/tokenizer/inkling2_cases.json"
        ))
        .unwrap();
        let ids_of = |v: &JsonValue| -> Vec<i32> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap() as i32)
                .collect()
        };
        for case in cases.get("encode").unwrap().as_array().unwrap() {
            let text = case.get("text").unwrap().as_str().unwrap();
            assert_eq!(
                tg.encode(text, true),
                ids_of(case.get("ids").unwrap()),
                "{text:?}"
            );
        }
        for case in cases.get("decode").unwrap().as_array().unwrap() {
            let ids = ids_of(case.get("ids").unwrap());
            let skip = case.get("skip_special").unwrap().as_bool().unwrap();
            let want = case.get("text").unwrap().as_str().unwrap();
            assert_eq!(tg.decode(&ids, skip), want, "{ids:?}");
        }
    }
}

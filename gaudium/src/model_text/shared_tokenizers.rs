//! One tokenizer for the models of a list that have the same tokenizer files.
//!
//! A tokenizer holds each vocabulary entry several times over: 40 to 90 MiB of host memory. A
//! server lists one checkpoint under several names (with and without a drafter, in several number
//! formats), and the FP8 folder of a model carries a copy of the files of the original.

use super::{check_token_rows, ModelText, MtSource};
use crate::tokenizer::{tiktoken, tokenizer_file_of_dir, Tokenizer, TokenizerFile};
use std::{
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
    sync::Arc,
};

/// The tokenizers read so far, each with the files it was made of.
#[derive(Default)]
pub struct SharedTokenizers(Vec<(Files, Arc<Tokenizer>)>);

/// Everything a tokenizer is made of.
enum Files {
    /// A `tokenizer.json`.
    Json(PathBuf),
    /// A rank table, and the configuration that names its special tokens.
    Ranks(PathBuf, Option<PathBuf>),
}

impl Files {
    /// The files of `text`'s tokenizer; `None` for one inside a GGUF file, or without any.
    fn of(text: &ModelText) -> Option<Self> {
        if !matches!(text.tokenizer_source(), MtSource::MtFromDir) {
            return None;
        }
        Some(match tokenizer_file_of_dir(&text.dir)? {
            TokenizerFile::Json(p) | TokenizerFile::Tekken(p) => Self::Json(p),
            TokenizerFile::Tiktoken(p) => {
                Self::Ranks(p, tiktoken::config_of_dir(&text.dir).map(|(name, _)| text.dir.join(name)))
            }
        })
    }

    // TODO(rusty-bends-overhaul): equal files give equal tokenizers: every file a tokenizer is made
    // of is compared, byte for byte.
    fn same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Json(a), Self::Json(b)) => same_bytes(a, b),
            (Self::Ranks(a, None), Self::Ranks(b, None)) => same_bytes(a, b),
            (Self::Ranks(a, Some(ca)), Self::Ranks(b, Some(cb))) => same_bytes(ca, cb) && same_bytes(a, b),
            _ => false,
        }
    }
}

impl SharedTokenizers {
    /// The tokenizer of `text`, one read before when that was made of the same files. Refused like
    /// [`ModelText::tokenizer_for`] when it names a token id this model has no row for.
    pub fn of(&mut self, text: &ModelText, vocab_rows: u64) -> Result<Arc<Tokenizer>, String> {
        let files = Files::of(text);
        let known = files.as_ref().and_then(|f| self.0.iter().find(|(k, _)| k.same(f)));
        let tok = match known {
            Some((_, tok)) => Arc::clone(tok),
            None => {
                let tok = Arc::new(text.tokenizer()?);
                self.0.extend(files.map(|f| (f, Arc::clone(&tok))));
                tok
            }
        };
        check_token_rows(tok.vocab_size() as u64, vocab_rows)?;
        Ok(tok)
    }
}

/// Whether two files hold the same bytes. A file that cannot be read is like no other.
fn same_bytes(a: &Path, b: &Path) -> bool {
    let equal = || -> std::io::Result<bool> {
        if a.canonicalize()? == b.canonicalize()? {
            return Ok(true);
        }
        let (a, b) = (File::open(a)?, File::open(b)?);
        let len = a.metadata()?.len();
        if len != b.metadata()?.len() {
            return Ok(false);
        }
        let (mut a, mut b) = (BufReader::new(a), BufReader::new(b));
        let (mut x, mut y) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
        let mut left = len;
        while left > 0 {
            let n = left.min(x.len() as u64) as usize;
            a.read_exact(&mut x[..n])?;
            b.read_exact(&mut y[..n])?;
            if x[..n] != y[..n] {
                return Ok(false);
            }
            left -= n as u64;
        }
        Ok(true)
    };
    equal().unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::test_tokenizer_json;

    fn model(root: &Path, name: &str, files: &[(&str, &str)]) -> ModelText {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        for (file, text) in files {
            std::fs::write(dir.join(file), text).unwrap();
        }
        ModelText::open(&dir).unwrap()
    }

    #[test]
    fn models_with_the_same_files_have_one_tokenizer() {
        let root = std::env::temp_dir().join(format!("gaudium-shared-tokenizers-{}", std::process::id()));
        // (as long as each other, with one token named differently)
        let (json, other) = (test_tokenizer_json(&[("<|a|>", true)]), test_tokenizer_json(&[("<|b|>", true)]));
        assert_eq!(json.len(), other.len());
        let mut all = SharedTokenizers::default();
        let first = model(&root, "first", &[("tokenizer.json", &json)]);
        let a = all.of(&first, 1 << 20).unwrap();
        assert!(Arc::ptr_eq(&a, &all.of(&first, 1 << 20).unwrap()), "the same folder under a second name");
        let copy = model(&root, "copy", &[("tokenizer.json", &json)]);
        assert!(Arc::ptr_eq(&a, &all.of(&copy, 1 << 20).unwrap()), "a folder with a copy of the file");
        let b = all.of(&model(&root, "other", &[("tokenizer.json", &other)]), 1 << 20).unwrap();
        assert!(!Arc::ptr_eq(&a, &b));
        assert!(a.token_id("<|a|>").is_some() && a.token_id("<|b|>").is_none());
        assert!(b.token_id("<|b|>").is_some() && b.token_id("<|a|>").is_none());
        // each model's own rows are checked, a tokenizer read before or not
        let rows = a.vocab_size() as u64;
        assert!(all.of(&copy, rows).is_ok());
        assert!(all.of(&copy, rows - 1).err().expect("refused").contains("rows"));
        // no tokenizer at all: the same message as without sharing
        let none = model(&root, "none", &[]);
        assert_eq!(all.of(&none, rows).err(), none.tokenizer().err());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_rank_table_is_shared_only_with_the_same_special_tokens() {
        let root = std::env::temp_dir().join(format!("gaudium-shared-ranks-{}", std::process::id()));
        let ranks: String = (0..=255u8).map(|b| format!("{} {b}\n", crate::base64::encode(&[b]))).collect();
        let config = |name: &str| {
            format!(r#"{{"added_tokens_decoder": {{"256": {{"content": "{name}", "special": true}}}}}}"#)
        };
        let (x, y) = (config("<|x|>"), config("<|y|>"));
        let mut all = SharedTokenizers::default();
        let mut of = |name: &str, files: &[(&str, &str)]| all.of(&model(&root, name, files), 1 << 20).unwrap();
        let table = ("tiktoken.model", ranks.as_str());
        let a = of("a", &[table, ("tokenizer_config.json", &x)]);
        let same = of("same", &[table, ("tokenizer_config.json", &x)]);
        let named = of("named", &[table, ("tokenizer_config.json", &y)]);
        let bare = of("bare", &[table]);
        assert!(Arc::ptr_eq(&a, &same));
        assert!(!Arc::ptr_eq(&a, &named) && !Arc::ptr_eq(&a, &bare) && !Arc::ptr_eq(&named, &bare));
        assert_eq!((a.token_id("<|x|>"), named.token_id("<|y|>")), (Some(256), Some(256)));
        assert_eq!(bare.token_id("<|x|>"), None);
        std::fs::remove_dir_all(&root).unwrap();
    }
}

//! Reads lists of token ids. Shared by the engine CLI and the native OpenRattle checkpoint tool.
use gaudium_text::tokenizer::Tokenizer;

/// Token ids of a `--force-tokens-file` (comma or whitespace separated). A negative id, or one
/// too large for a token id, refuses the file; the engine refuses an id past the model's
/// vocabulary before it generates anything.
pub fn parse_force_tokens(text: &str) -> Result<Vec<i32>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .ok()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| {
                    format!("invalid forced token id '{s}' (expected 0..={})", i32::MAX)
                })
        })
        .collect()
}

pub fn print_tokenization(tok: &Tokenizer, text: &str) {
    let ids = tok.encode(text, true);
    let decoded = tok.decode(&ids, false);
    println!("vocab={} tokens={}", tok.vocab_size(), ids.len());
    println!("ids={ids:?}");
    println!("decoded={decoded:?}");
}

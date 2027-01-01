//! Whether a token id from a client is inside the vocabulary.
//!
//! Prompt token ids a client sends: a plain completion request may give its prompt as token ids
//! instead of text, and those ids go to the engine's embedding lookup as they are.
//!
//! The caller (`src/server/completion.rs`) parses the ids from the request body (refusing
//! values that are not non-negative integers) and asks this file whether each one may run.

/// A client's prompt token id may run: it is a row of the model's embedding (`rows`) and a token
/// the model's tokenizer names (`names` entries).
#[inline]
pub fn prompt_token_ok(id: u64, rows: u64, names: u64) -> bool {
    ((((id) < (rows))) && (((id) < (names))))
}

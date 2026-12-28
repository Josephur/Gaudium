//! The text of a request and of a reply: tokenizers, and the grammar that holds a reply to a schema.

use gaudium_files::{base64, json};
use gaudium_snapshot::verified;

pub mod grammar;
pub mod tokenizer;

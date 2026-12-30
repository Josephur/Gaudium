//! Where a model's tokenizer, chat template and token names come from, and the bounds of its vocabulary.
//!
//! Model text resources: where a model's tokenizer, chat template, special-token names, sampling
//! defaults and context limit come from, the bounds on a vocabulary read from GGUF metadata, what
//! each kind of vocabulary entry may do, and the chat form the command line renders a prompt with.
//!
//! The caller (`src/model_text.rs`, `src/tokenizer/gguf.rs`, `src/main.rs`) reads the files
//! and the metadata; every choice it makes about them is a function here:
//!   - the source of one resource: the model file's own GGUF metadata, a file of the directory
//!     (the checkpoint directory, or the one that holds the GGUF file), or none;
//!   - a vocabulary read from a file is usable (tokens, one type per token, a size limit);
//!   - a token id read from metadata names a token of the vocabulary;
//!   - what an entry of each kind does when text is encoded and decoded;
//!   - how `--generate --chat` formats a prompt: a family's built-in form or the model's template.
//! The numbering of the GGUF token types and the names of the metadata keys are format facts of
//! an outside specification; they live in Rust with tests.

/// Where one text resource of a model comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtSource {
    MtFromFile,
    MtFromDir,
    MtAbsent,
}

/// What a vocabulary entry is (from the token type a GGUF file gives it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtTokKind {
    MtTokNormal,
    MtTokControl,
    MtTokUser,
    MtTokUnused,
}

/// How the command line formats a `--chat` prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtChatForm {
    MtChatGemma,
    MtChatChatml,
    MtChatTemplate,
    MtChatNone,
}

#[inline]
pub fn mt_dir_or_absent(in_dir: bool) -> MtSource {
    match in_dir {
        true => MtSource::MtFromDir,
        false => MtSource::MtAbsent,
    }
}

/// The source of one resource. `gguf`: the model is given as a GGUF file (or a directory of its
/// shards); `in_file`: the file's metadata carries the resource; `in_dir`: the directory has it.
/// The file's own metadata wins (it was written with the weights it describes); a file of the
/// directory fills in only what the metadata lacks.
#[inline]
pub fn mt_source(gguf: bool, in_file: bool, in_dir: bool) -> MtSource {
    match gguf {
        true => match in_file {
        true => MtSource::MtFromFile,
        false => mt_dir_or_absent(in_dir),
    },
        false => mt_dir_or_absent(in_dir),
    }
}

#[inline]
pub fn mt_is_file(s: MtSource) -> bool {
    match s {
        MtSource::MtFromFile => true,
        MtSource::MtFromDir => false,
        MtSource::MtAbsent => false,
    }
}

#[inline]
pub fn mt_is_dir(s: MtSource) -> bool {
    match s {
        MtSource::MtFromFile => false,
        MtSource::MtFromDir => true,
        MtSource::MtAbsent => false,
    }
}

/// A vocabulary of `n` tokens with `t` token types read from a file is usable: at least one
/// token, one type per token, and at most `lim` tokens. `lim` is the caller's limit (ids are
/// 32-bit signed integers).
#[inline]
pub fn mt_vocab_ok(n: u64, t: u64, lim: u64) -> bool {
    ((((((n) > (0_u64))) && (((t) == (n))))) && (((n) <= (lim))))
}

/// A token id read from metadata names a token of a vocabulary of `n` tokens.
#[inline]
pub fn mt_id_ok(id: u64, n: u64) -> bool {
    ((id) < (n))
}

/// Matched as a whole in the text before the rest is split and merged.
#[inline]
pub fn mt_tok_added(k: MtTokKind) -> bool {
    match k {
        MtTokKind::MtTokNormal => false,
        MtTokKind::MtTokControl => true,
        MtTokKind::MtTokUser => true,
        MtTokKind::MtTokUnused => false,
    }
}

/// Left out of a decode that skips special tokens.
#[inline]
pub fn mt_tok_special(k: MtTokKind) -> bool {
    match k {
        MtTokKind::MtTokNormal => false,
        MtTokKind::MtTokControl => true,
        MtTokKind::MtTokUser => false,
        MtTokKind::MtTokUnused => false,
    }
}

/// Encoding may produce it (it is in the vocabulary map; an unused entry only decodes).
#[inline]
pub fn mt_tok_encodable(k: MtTokKind) -> bool {
    match k {
        MtTokKind::MtTokNormal => true,
        MtTokKind::MtTokControl => true,
        MtTokKind::MtTokUser => true,
        MtTokKind::MtTokUnused => false,
    }
}

#[inline]
pub fn mt_builtin_form(gemma_turns: bool) -> MtChatForm {
    match gemma_turns {
        true => MtChatForm::MtChatGemma,
        false => MtChatForm::MtChatChatml,
    }
}

#[inline]
pub fn mt_template_or_none(template: bool) -> MtChatForm {
    match template {
        true => MtChatForm::MtChatTemplate,
        false => MtChatForm::MtChatNone,
    }
}

/// `gemma_turns`: the vocabulary has the Gemma 4 turn marker; `builtin`: the family has a built-in
/// chat form; `template`: the model has a chat template that parses. A family with a built-in form
/// keeps it (its token streams are the ones checked on the card); another renders the model's own
/// template, and without one there is no chat form.
#[inline]
pub fn mt_cli_chat(gemma_turns: bool, builtin: bool, template: bool) -> MtChatForm {
    match builtin {
        true => mt_builtin_form(gemma_turns),
        false => mt_template_or_none(template),
    }
}

/// Whether the command line loads the model's chat template: `--chat` is on (`chat`) and the family
/// has no built-in chat form that `mt_cli_chat` would prefer (`builtin`).
#[inline]
pub fn mt_cli_wants_template(chat: bool, builtin: bool) -> bool {
    ((chat) && ((!(builtin))))
}

#[inline]
pub fn mt_chat_is_template(f: MtChatForm) -> bool {
    match f {
        MtChatForm::MtChatGemma => false,
        MtChatForm::MtChatChatml => false,
        MtChatForm::MtChatTemplate => true,
        MtChatForm::MtChatNone => false,
    }
}

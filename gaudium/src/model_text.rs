//! A model's text resources, for a model given as a checkpoint directory or as a GGUF file (or
//! a directory holding one GGUF model): its tokenizer, chat template, the special-token names the
//! template may use, the model description (`ModelSpec`), its context limit and its default
//! sampling settings. The command line, the server and the engines ask here instead of reading
//! the checkpoint's files themselves.
//!
//! Where each resource comes from (`gaudium/decisions/src/model_text.rs`, `mt_source`):
//! - a checkpoint directory: its own files (`config.json`; `tokenizer.json`, else `tiktoken.model`
//!   with the special tokens of `tokenizer_config.json`, else `tokenizer-compat/tokenizer.json`;
//!   `chat_template.jinja` or the `chat_template` of `tokenizer_config.json`, else the same two in
//!   `tokenizer-compat/`; `generation_config.json`);
//! - a GGUF model: the file's own metadata whenever it carries the resource (it was written with
//!   the weights it describes, so its vocabulary is the one the embedding rows were trained on);
//!   a file of the directory that holds the GGUF file fills in only what the metadata lacks.
//!   A GGUF build published with the original text files beside it therefore uses the file's
//!   metadata for everything it carries, and the files beside it are not read for those.
//!
//! What a GGUF file gives in place of each checkpoint file:
//! - `config.json`: the family's description built from the `<arch>.*` keys (Inkling 2:
//!   `engine::inkling2::gguf_source::config_json`, Qwen3.5 / 3.8: `gguf::qwen35::config_json`);
//!   the context limit is `<arch>.context_length`;
//! - `tokenizer.json`: `tokenizer.ggml.*` (`Tokenizer::from_gguf`);
//! - the chat template: `tokenizer.chat_template`;
//! - the special-token names of `tokenizer_config.json`: the token texts of
//!   `tokenizer.ggml.{bos,eos,padding,unknown}_token_id`. A `response_template` has no GGUF
//!   form: a template whose own markers give the output form (the Inkling 2 block form) does not
//!   need one; another template is parsed in the default form;
//! - `generation_config.json`: `general.sampling.{temp,top_k,top_p}`.
//!
//! A Qwen4 checkpoint (`tokenizer_class` `Qwen4Tokenizer`, [`ModelText::uses_qwen4_protocol`])
//! encodes chats with its own segment protocol ([`qwen4_chat`]) rather than a Jinja template: its
//! Jinja copy in `tokenizer-compat/` renders the same text, but tokenizing that text in one piece
//! turns control-token strings in message data into control tokens.

pub mod mistral_chat;
pub mod qwen4_chat;
#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod rattle_chat;
mod shared_tokenizers;
pub use shared_tokenizers::SharedTokenizers;

pub use mistral_chat::{
    encode_mistral_chat, encode_mistral_one_turn, encode_mistral_one_turn_with_images,
    encode_mistral_segments, format_mistral_segments, render_mistral_string, ChatSegment,
    MistralChatOptions, MISTRAL_DEFAULT_EFFORT, MISTRAL_DEFAULT_EFFORT_LEVELS,
};
pub use qwen4_chat::{
    encode_qwen4_chat, encode_qwen4_one_turn, encode_qwen4_one_turn_with_images,
    encode_qwen4_segments, format_qwen4_segments, render_qwen4_string, Qwen4ChatOptions,
    Qwen4Effort, Qwen4Segment,
};

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::gguf::Gguf;
use crate::json::{parse_json, quote_json, JsonValue};
use crate::model_spec::ModelSpec;
use crate::tokenizer::{tokenizer_file_of_dir, Tokenizer};
use crate::decisions as v;
use crate::decisions::MtSource;

/// Refuses a model whose tokenizer names `names` token ids (`0..names`: its vocabulary and its
/// added and special tokens) when its embedding has fewer than `names` rows. A client can make
/// the tokenizer produce any of those ids (a special token by writing its text), so an id past
/// the rows would read past the end of the embedding table. The last id must pass the verified
/// `prompt_token_ok`, the check a prompt given as ids passes.
// TODO(proof #1217): a model loads only if every id its tokenizer can produce is below its embedding rows (names == 0 or prompt_token_ok(names - 1, rows, names)).
pub fn check_token_rows(names: u64, rows: u64) -> Result<(), String> {
    if names == 0 || v::prompt_token_ok(names - 1, rows, names) {
        return Ok(());
    }
    Err(format!(
        "the tokenizer names token ids up to {} but the model's embedding has {rows} rows \
         (vocab_size): the tokenizer and the weights do not belong together",
        names - 1
    ))
}

/// The special-token names of a chat template and the GGUF keys of their ids.
const TOKEN_KEYS: [(&str, &str); 4] = [
    ("bos_token", "tokenizer.ggml.bos_token_id"),
    ("eos_token", "tokenizer.ggml.eos_token_id"),
    ("pad_token", "tokenizer.ggml.padding_token_id"),
    ("unk_token", "tokenizer.ggml.unknown_token_id"),
];

/// The sampling settings of `generation_config.json` and their GGUF keys.
const SAMPLING_KEYS: [(&str, &str); 3] = [
    ("temperature", "general.sampling.temp"),
    ("top_k", "general.sampling.top_k"),
    ("top_p", "general.sampling.top_p"),
];

/// The text resources of one model path.
#[derive(Clone)]
pub struct ModelText {
    path: PathBuf,
    /// Where the side files are: the checkpoint directory, or the directory holding the GGUF.
    dir: PathBuf,
    gguf: Option<Arc<Gguf>>,
    /// What [`Self::embedding_special_tokens`] read: a tokenizer file is megabytes of JSON.
    embeds: std::sync::OnceLock<EmbedSpecialTokens>,
}

impl ModelText {
    /// Synthetic unloaded handle for unit/HTTP tests that do not read model files from disk.
    pub fn synthetic(dir: PathBuf) -> Self {
        Self {
            path: dir.clone(),
            dir,
            gguf: None,
            embeds: Default::default(),
        }
    }

    /// A checkpoint directory, a GGUF file, or a directory holding one GGUF model (the GGUF
    /// metadata is read here; tensors are not touched).
    pub fn open(path: &Path) -> Result<Self, String> {
        if crate::gguf::looks_like_gguf(path) {
            let g = Gguf::open(path).map_err(|e| e.to_string())?;
            return Ok(Self::from_gguf(path, Arc::new(g)));
        }
        Ok(Self {
            path: path.to_path_buf(),
            dir: path.to_path_buf(),
            gguf: None,
            embeds: Default::default(),
        })
    }

    /// A GGUF model already opened from `path`.
    pub fn from_gguf(path: &Path, g: Arc<Gguf>) -> Self {
        let dir = if path.is_dir() {
            path.to_path_buf()
        } else {
            path.parent().map(Path::to_path_buf).unwrap_or_default()
        };
        Self {
            path: path.to_path_buf(),
            dir,
            gguf: Some(g),
            embeds: Default::default(),
        }
    }

    /// The path as given.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The GGUF model, when the path is one.
    pub fn gguf(&self) -> Option<&Arc<Gguf>> {
        self.gguf.as_ref()
    }

    /// Where one resource comes from: `in_file`, the GGUF metadata carries it; `in_dir`, the
    /// directory has it.
    fn source(&self, in_file: bool, in_dir: bool) -> MtSource {
        // without a GGUF file `in_file` is ignored (law `mt_checkpoint_never_file`)
        v::mt_source(self.gguf.is_some(), in_file, in_dir)
    }

    fn read_dir_file(&self, name: &str) -> Option<String> {
        std::fs::read_to_string(self.dir.join(name)).ok()
    }

    fn dir_has(&self, name: &str) -> bool {
        self.dir.join(name).is_file()
    }

    /// The `config.json` (or Mistral `params.json`) text of the model: the checkpoint's file,
    /// or the description built from a GGUF file's metadata.
    pub fn config_json(&self) -> Result<String, String> {
        let from_file = self.gguf.as_deref().map(|g| gguf_config_json(&self.path, g));
        let in_file = matches!(from_file, Some(Ok(_)));
        let dir_cfg = if self.dir_has("config.json") {
            Some("config.json")
        } else if self.dir_has("params.json") {
            Some("params.json")
        } else {
            None
        };
        match self.source(in_file, dir_cfg.is_some()) {
            MtSource::MtFromFile => from_file.unwrap_or_else(|| Err(String::new())),
            MtSource::MtFromDir => {
                let name = dir_cfg.unwrap_or("config.json");
                std::fs::read_to_string(self.dir.join(name))
                    .map_err(|e| format!("{}: {e}", self.dir.join(name).display()))
            }
            MtSource::MtAbsent => Err(match from_file {
                Some(Err(e)) => e,
                _ => format!("no config.json or params.json in {}", self.dir.display()),
            }),
        }
    }

    /// The model description.
    pub fn spec(&self) -> Result<ModelSpec, String> {
        let text = self.config_json()?;
        let mut spec = ModelSpec::from_config_json(&text).map_err(|e| e.to_string())?;
        // (a GGUF file states its own pooling and on-disk tensor encoding)
        match self.gguf.as_deref() {
            Some(g) => {
                spec.disk_format = Some(crate::gguf::inspect::disk_weight_format(g));
                Ok(spec)
            }
            None => spec.pooled_as(&self.path).map_err(|e| e.to_string()),
        }
    }

    /// The model's own context limit (`max_position_embeddings` of the text config, else its
    /// `model_max_length`, or `<arch>.context_length` of a GGUF file); `None` when none is stated.
    pub fn max_positions(&self) -> Option<u64> {
        let from_file = self
            .gguf
            .as_deref()
            .and_then(|g| g.arch_kv("context_length"))
            .and_then(|x| x.as_u64())
            .filter(|&n| n > 0);
        let dir_cfg = if self.dir_has("config.json") {
            Some("config.json")
        } else if self.dir_has("params.json") {
            Some("params.json")
        } else {
            None
        };
        match self.source(from_file.is_some(), dir_cfg.is_some()) {
            MtSource::MtFromFile => from_file,
            MtSource::MtFromDir => {
                let name = dir_cfg.unwrap_or("config.json");
                let root = parse_json(&self.read_dir_file(name)?).ok()?;
                let tc = root.get("text_config").unwrap_or(&root);
                ["max_position_embeddings", "model_max_length"]
                    .iter()
                    .find_map(|k| tc.get(k).and_then(JsonValue::as_u64).filter(|&n| n > 0))
            }
            MtSource::MtAbsent => None,
        }
    }

    /// The tokenizer, refused when it names a token id the model's embedding (`spec.tokens`
    /// rows of the checkpoint) has no row for ([`check_token_rows`]). Every load that runs a model
    /// reads its tokenizer here.
    pub fn tokenizer_for(&self, spec: &ModelSpec) -> Result<Tokenizer, String> {
        let tok = self.tokenizer()?;
        check_token_rows(tok.vocab_size() as u64, spec.tokens)?;
        Ok(tok)
    }

    /// Where [`Self::tokenizer`] comes from.
    fn tokenizer_source(&self) -> MtSource {
        let in_file = self
            .gguf
            .as_deref()
            .is_some_and(|g| g.kv("tokenizer.ggml.model").is_some());
        self.source(in_file, tokenizer_file_of_dir(&self.dir).is_some())
    }

    /// The tokenizer: the directory's tokenizer file (`tokenizer.json`, `tiktoken.model` or
    /// `tokenizer-compat/tokenizer.json`, [`tokenizer_file_of_dir`]), or a GGUF file's
    /// `tokenizer.ggml.*` metadata.
    pub fn tokenizer(&self) -> Result<Tokenizer, String> {
        match self.tokenizer_source() {
            MtSource::MtFromFile => {
                let g = self.gguf.as_deref().expect("source is the GGUF file");
                Tokenizer::from_gguf(g)
                    .map_err(|e| format!("tokenizer of {}: {e}", self.path.display()))
            }
            MtSource::MtFromDir => Tokenizer::open_checkpoint_dir(&self.dir),
            MtSource::MtAbsent => Err(format!(
                "no tokenizer: {} has no tokenizer.json{}",
                self.dir.display(),
                if self.gguf.is_some() {
                    " and the GGUF file no tokenizer.ggml metadata"
                } else {
                    ""
                }
            )),
        }
    }

    /// The parsed `tokenizer_config.json` of the directory (else of `tokenizer-compat/`).
    fn dir_tokenizer_config(&self) -> Option<JsonValue> {
        ["tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"]
            .iter()
            .find_map(|name| parse_json(&self.read_dir_file(name)?).ok())
    }

    /// The chat template of the directory: `chat_template.jinja`, else the `chat_template` of
    /// `tokenizer_config.json`, else the same two in `tokenizer-compat/`.
    fn dir_chat_template(&self) -> Option<String> {
        ["", "tokenizer-compat/"].iter().find_map(|sub| {
            self.read_dir_file(&format!("{sub}chat_template.jinja")).or_else(|| {
                let text = self.read_dir_file(&format!("{sub}tokenizer_config.json"))?;
                template_of_config(&parse_json(&text).ok()?)
            })
        })
    }

    /// The checkpoint encodes chats with the Qwen4 segment protocol ([`qwen4_chat`]): its
    /// `tokenizer_config.json` names the `Qwen4Tokenizer` class. A GGUF file never does.
    pub fn uses_qwen4_protocol(&self) -> bool {
        self.gguf.is_none()
            && self
                .read_dir_file("tokenizer_config.json")
                .and_then(|t| parse_json(&t).ok())
                .is_some_and(|c| {
                    c.get("tokenizer_class").and_then(JsonValue::as_str) == Some("Qwen4Tokenizer")
                })
    }

    /// The checkpoint encodes chats with the Mistral v15 Tekken protocol ([`mistral_chat`]):
    /// its directory carries `tekken.json` (and no `tokenizer.json` or `tiktoken.model`).
    pub fn uses_tekken_protocol(&self) -> bool {
        self.gguf.is_none()
            && matches!(
                tokenizer_file_of_dir(&self.dir),
                Some(crate::tokenizer::TokenizerFile::Tekken(_))
            )
    }

    /// Metadata from `tekken.json` (version, image geometry, reasoning effort levels, json_schema)
    /// when [`Self::uses_tekken_protocol`] is true.
    pub fn tekken_meta(&self) -> Option<Result<crate::tokenizer::tekken::TekkenMeta, String>> {
        self.uses_tekken_protocol().then(|| {
            crate::tokenizer::tekken::TekkenMeta::from_dir(&self.dir).map_err(|e| e.to_string())
        })
    }

    /// The chat template's source text and the configuration it is read with (the special-token
    /// names, and for a checkpoint the rest of its `tokenizer_config.json`). `None` source: the
    /// model has no template.
    pub fn chat_template(&self) -> (Option<String>, Option<JsonValue>) {
        let dir_config = self.dir_tokenizer_config();
        let file_source = self
            .gguf
            .as_deref()
            .and_then(|g| g.get_str("tokenizer.chat_template"))
            .map(str::to_string);
        let dir_source = self.dir_chat_template();
        let source = match self.source(file_source.is_some(), dir_source.is_some()) {
            MtSource::MtFromFile => file_source,
            MtSource::MtFromDir => dir_source,
            MtSource::MtAbsent => None,
        };
        let file_tokens = self.gguf.as_deref().and_then(gguf_token_names);
        let config = match self.source(file_tokens.is_some(), dir_config.is_some()) {
            MtSource::MtFromFile => file_tokens,
            MtSource::MtFromDir => dir_config,
            MtSource::MtAbsent => None,
        };
        (source, config)
    }

    /// The chat template's source text alone.
    pub fn chat_template_source(&self) -> Option<String> {
        self.chat_template().0
    }

    /// The model's default sampling settings as `generation_config.json` text (a GGUF file's
    /// `general.sampling.*` keys in that form); `None`: the model states none.
    pub fn generation_config(&self) -> Option<String> {
        let file = self.gguf.as_deref().and_then(gguf_sampling_json);
        match self.source(file.is_some(), self.dir_has("generation_config.json")) {
            MtSource::MtFromFile => file,
            MtSource::MtFromDir => self.read_dir_file("generation_config.json"),
            MtSource::MtAbsent => None,
        }
    }

    /// The tokens the generation defaults say the model must never emit (`suppress_tokens`), in
    /// order, each once. A multimodal checkpoint lists its media markers there.
    // TODO(proof #1217): every listed id is returned or the list is refused.
    pub fn suppressed_ids(&self) -> Result<Vec<u32>, String> {
        let cfg = self.generation_config().and_then(|t| parse_json(&t).ok());
        let list = match cfg.as_ref().and_then(|c| c.get("suppress_tokens")) {
            None | Some(JsonValue::Null) => return Ok(Vec::new()),
            Some(v) => v.as_array().ok_or("generation_config.json: suppress_tokens is not a list")?,
        };
        let id = |v: &JsonValue| v.as_i64().and_then(|n| u32::try_from(n).ok());
        let mut ids: Vec<u32> =
            list.iter().map(id).collect::<Option<_>>().ok_or("generation_config.json: suppress_tokens holds something other than token ids")?;
        ids.sort_unstable();
        ids.dedup();
        Ok(ids)
    }

    /// The end tokens the generation defaults name (`eos_token_id`: one id or a list). Some
    /// checkpoints list their end-of-turn token only there, not in `config.json`.
    pub fn generation_eos_ids(&self) -> Vec<i32> {
        let Some(cfg) = self.generation_config().and_then(|t| parse_json(&t).ok()) else {
            return Vec::new();
        };
        let id = |v: &JsonValue| v.as_i64().and_then(|n| i32::try_from(n).ok()).filter(|n| *n >= 0);
        match cfg.get("eos_token_id") {
            Some(v) => match v.as_array() {
                Some(list) => list.iter().filter_map(id).collect(),
                None => id(v).into_iter().collect(),
            },
            None => Vec::new(),
        }
    }

    /// The token a text without a chat template starts with: the begin token of a model that names
    /// one and does not say it adds none. A byte-level `tokenizer.json` puts nothing around a text,
    /// so a model with one gets its begin token only where it asks for it (a MiniCPM-o file names
    /// its turn marker as begin token, and its tokenizer adds it to no text).
    pub fn begin_id(&self, tok: &Tokenizer) -> Option<i32> {
        if self.uses_tekken_protocol() {
            return tok.token_id(mistral_chat::BOS);
        }
        let cfg = self.chat_template().1?;
        let from_file = self.gguf.as_deref().and_then(|g| g.kv("tokenizer.ggml.add_bos_token")).and_then(|v| v.as_bool());
        let adds = from_file.or_else(|| cfg.get("add_bos_token").and_then(JsonValue::as_bool));
        if adds == Some(false) {
            return None;
        }
        let name = cfg.get("bos_token")?;
        let id = tok.token_id(name.as_str().or_else(|| name.get("content")?.as_str())?)?;
        (adds == Some(true) || !self.byte_level_file()).then_some(id)
    }

    /// Whether the checkpoint's `tokenizer.json` ends in the byte-level post-processor alone, which
    /// adds no token to a text.
    fn byte_level_file(&self) -> bool {
        self.gguf.is_none()
            && self.read_dir_file("tokenizer.json").and_then(|s| parse_json(&s).ok()).is_some_and(|t| {
                t.get("post_processor").and_then(|p| p.get("type")).and_then(JsonValue::as_str) == Some("ByteLevel")
            })
    }

    /// The tokens a model reads when `text` is a conversation: its first third a user message, its
    /// second the model's answer, its last another user message, in the chat template; one user
    /// message where the text is too short, and the begin token and the text where the model has no
    /// template. The begin token and the turn markers carry a model's largest activations, so a
    /// calibration has to see them. The second value names the framing for the table the calibration
    /// writes.
    // TODO(proof #1217): the ids hold the text's own tokens and every marker a request adds.
    pub fn request_ids(&self, tok: &Tokenizer, text: &str) -> Result<(Vec<i32>, &'static str), String> {
        if self.uses_tekken_protocol() {
            let meta = self.tekken_meta().transpose()?;
            let turn = |(role, content): (&str, &str)| {
                JsonValue::Object(
                    [("role", role), ("content", content)]
                        .map(|(k, v)| (k.to_string(), JsonValue::Str(v.into())))
                        .into(),
                )
            };
            let (turns, framing) = match thirds(text) {
                Some([ask, answer, next]) => (
                    vec![("user", ask), ("assistant", answer), ("user", next)],
                    "mistral v15 protocol, user and assistant turns",
                ),
                None => (vec![("user", text)], "mistral v15 protocol"),
            };
            let msgs: Vec<JsonValue> = turns.into_iter().map(turn).collect();
            let opts = MistralChatOptions::from_meta(meta.as_ref());
            return Ok((encode_mistral_chat(tok, &msgs, &[], &opts)?, framing));
        }
        if self.chat_template_source().is_some() {
            let turn = |(role, content): (&str, &str)| {
                JsonValue::Object([("role", role), ("content", content)].map(|(k, v)| (k.to_string(), JsonValue::Str(v.into()))).into())
            };
            let (turns, framing) = match thirds(text) {
                Some([ask, answer, next]) => (vec![("user", ask), ("assistant", answer), ("user", next)], "chat template, user and assistant turns"),
                None => (vec![("user", text)], "chat template"),
            };
            let asked = crate::server::render_messages(&self.path, turns.into_iter().map(turn).collect())?;
            return Ok((tok.encode(&asked, true), framing));
        }
        let begin = self.begin_id(tok);
        let framing = if begin.is_some() { "begin token" } else { "raw" };
        Ok((begin.into_iter().chain(tok.encode(text, true)).collect(), framing))
    }

    /// What an embedding checkpoint asks the model to do with an input that names nothing else (the
    /// default prompt of its `config_sentence_transformers.json`).
    pub fn embedding_instruction(&self) -> Option<String> {
        let cfg = parse_json(&self.read_dir_file("config_sentence_transformers.json")?).ok()?;
        let name = cfg.get("default_prompt_name").and_then(JsonValue::as_str)?;
        cfg.get("prompts")?.get(name)?.as_str().filter(|s| !s.is_empty()).map(str::to_owned)
    }

    /// `text` as embedding requests of this model carry it: as it stands, and as a user turn of the
    /// checkpoint's chat template where it has one. Each with the framing's name, as in
    /// [`Self::request_ids`].
    // TODO(proof #1217): every row of ids ends as an embedding request's does.
    pub fn embedding_ids(&self, tok: &Tokenizer, text: &str) -> Result<Vec<(Vec<i32>, &'static str)>, String> {
        let mut rows = vec![(self.encode_embedding_text(tok, text), "embedding text")];
        if self.chat_template_source().is_some() {
            let turn = JsonValue::Object([("role", "user"), ("content", text)].map(|(k, v)| (k.to_string(), JsonValue::Str(v.into()))).into());
            let asked = crate::server::render_messages(&self.path, vec![turn])?;
            rows.push((self.encode_embedding_text(tok, &asked), "embedding text in the chat template"));
        }
        Ok(rows)
    }

    /// Automatic BOS/EOS token IDs appended or prepended when tokenizing embedding inputs. `tok` is
    /// this model's tokenizer: the files are read once.
    pub fn embedding_special_tokens(&self, tok: &Tokenizer) -> EmbedSpecialTokens {
        *self.embeds.get_or_init(|| self.read_embedding_tokens(tok))
    }

    fn read_embedding_tokens(&self, tok: &Tokenizer) -> EmbedSpecialTokens {
        let valid_id = |id: i32| (id >= 0 && (id as usize) < tok.vocab_size()).then_some(id);
        if let Some(g) = self.gguf.as_deref() {
            let add_bos = g
                .kv("tokenizer.ggml.add_bos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let add_eos = g
                .kv("tokenizer.ggml.add_eos_token")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let bos = add_bos
                .then(|| g.kv("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u64()))
                .flatten()
                .and_then(|v| i32::try_from(v).ok())
                .and_then(valid_id);
            let eos = add_eos
                .then(|| g.kv("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u64()))
                .flatten()
                .and_then(|v| i32::try_from(v).ok())
                .and_then(valid_id);
            return EmbedSpecialTokens { bos, eos };
        }
        // The template the tokenizer itself applies to one text wins over the two switches: the
        // Qwen3 embedding checkpoints leave `add_eos_token` out and end every text by it.
        if let Some(sp) = self
            .read_dir_file("tokenizer.json")
            .and_then(|s| parse_json(&s).ok())
            .and_then(|t| single_text_tokens(t.get("post_processor")?, tok))
        {
            return sp;
        }
        let Some(cfg) = self
            .read_dir_file("tokenizer_config.json")
            .and_then(|s| parse_json(&s).ok())
        else {
            return EmbedSpecialTokens::default();
        };
        let resolve = |field: &str| -> Option<i32> {
            match cfg.get(field) {
                Some(JsonValue::Str(s)) => tok.token_id(s),
                Some(JsonValue::Object(_)) => cfg
                    .get(field)
                    .and_then(|o| o.get("content"))
                    .and_then(JsonValue::as_str)
                    .and_then(|s| tok.token_id(s)),
                _ => None,
            }
        };
        let add_bos = cfg
            .get("add_bos_token")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        let add_eos = cfg
            .get("add_eos_token")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false);
        EmbedSpecialTokens {
            bos: add_bos.then(|| resolve("bos_token")).flatten(),
            eos: add_eos.then(|| resolve("eos_token")).flatten(),
        }
    }

    /// Tokenizes a text input for embedding inference with `parse_special = true` and applies
    /// any automatic BOS/EOS tokens configured by the checkpoint.
    pub fn encode_embedding_text(&self, tok: &Tokenizer, text: &str) -> Vec<i32> {
        self.embedding_ends(tok, tok.encode(text, true))
    }

    /// `ids` of an embedding input between those tokens.
    pub fn embedding_ends(&self, tok: &Tokenizer, mut ids: Vec<i32>) -> Vec<i32> {
        let sp = self.embedding_special_tokens(tok);
        if let Some(bos) = sp.bos {
            ids.insert(0, bos);
        }
        if let Some(eos) = sp.eos {
            ids.push(eos);
        }
        ids
    }
}

/// The tokens a `tokenizer.json` post-processor puts around one text: those of its
/// `TemplateProcessing`, alone or in a `Sequence`. `None` without such a template, or with one of
/// another form than `[token] text [token]`.
fn single_text_tokens(processor: &JsonValue, tok: &Tokenizer) -> Option<EmbedSpecialTokens> {
    match processor.get("type")?.as_str()? {
        "Sequence" => processor.get("processors")?.as_array()?.iter().find_map(|p| single_text_tokens(p, tok)),
        "TemplateProcessing" => {
            let single = processor.get("single")?.as_array()?;
            let text = single.iter().position(|p| p.get("Sequence").is_some())?;
            let token = |p: &JsonValue| tok.token_id(p.get("SpecialToken")?.get("id")?.as_str()?);
            let side = |pieces: &[JsonValue]| match pieces {
                [] => Some(None),
                [one] => token(one).map(Some),
                _ => None,
            };
            Some(EmbedSpecialTokens { bos: side(&single[..text])?, eos: side(&single[text + 1..])? })
        }
        _ => None,
    }
}

/// Automatic BOS/EOS token IDs applied to string inputs on embedding models.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EmbedSpecialTokens {
    pub bos: Option<i32>,
    pub eos: Option<i32>,
}

/// The `chat_template` of a `tokenizer_config.json`: a string, or the default entry of a list of
/// named templates.
fn template_of_config(c: &JsonValue) -> Option<String> {
    match c.get("chat_template") {
        Some(JsonValue::Str(s)) => Some(s.clone()),
        Some(JsonValue::Array(list)) => list
            .iter()
            .find(|t| t.get("name").and_then(JsonValue::as_str) == Some("default"))
            .and_then(|t| t.get("template"))
            .and_then(JsonValue::as_str)
            .map(str::to_string),
        _ => None,
    }
}

/// The `config.json` text of a GGUF model of a family whose metadata Gaudium reads.
fn gguf_config_json(path: &Path, g: &Gguf) -> Result<String, String> {
    use crate::engine::inkling2::gguf_source as ink;
    if ink::is_family(g) {
        return ink::config_json(g);
    }
    if crate::gguf::qwen3::is_family(g) {
        return crate::gguf::qwen3::config_json(g);
    }
    if crate::gguf::qwen35::is_family(g) {
        // with the tower of a projector file beside it
        return crate::gguf::qwen35::model_config_json(path, g);
    }
    Err(format!(
        "no model description for GGUF architecture '{}' yet",
        g.arch()
    ))
}

/// Number of tokens of a GGUF vocabulary (0 when there is none).
fn gguf_vocab_len(g: &Gguf) -> u64 {
    g.kv("tokenizer.ggml.tokens")
        .and_then(|x| x.as_array())
        .map_or(0, |a| a.len())
}

/// `text` in three parts of about one length, cut before white space (`None`: it has none there).
// TODO(proof #1217): the parts are the text, in order, and none is blank.
fn thirds(text: &str) -> Option<[&str; 3]> {
    let cut = |from: usize| text.char_indices().find(|&(i, c)| i >= from && c.is_whitespace()).map(|(i, _)| i);
    let (a, b) = (cut(text.len() / 3)?, cut(text.len() * 2 / 3)?);
    let parts = [&text[..a], text.get(a..b)?, &text[b..]];
    parts.iter().all(|p| !p.trim().is_empty()).then_some(parts)
}

/// The text of token `id` of a GGUF vocabulary, when the id names one.
pub(crate) fn gguf_token_text(g: &Gguf, id: u64) -> Option<String> {
    let toks = g.kv("tokenizer.ggml.tokens")?.as_array()?;
    if !v::mt_id_ok(id, toks.len()) {
        return None;
    }
    std::str::from_utf8(toks.string_at(id)?)
        .ok()
        .map(str::to_string)
}

/// The special-token names of a GGUF file, as a `tokenizer_config.json` object holds them;
/// `None` when the file names none.
fn gguf_token_names(g: &Gguf) -> Option<JsonValue> {
    if gguf_vocab_len(g) == 0 {
        return None;
    }
    let mut entries = Vec::new();
    for (name, key) in TOKEN_KEYS {
        if let Some(text) = g.get_u64(key).and_then(|id| gguf_token_text(g, id)) {
            entries.push((name.to_string(), JsonValue::Str(text)));
        }
    }
    (!entries.is_empty()).then_some(JsonValue::Object(entries))
}

/// A GGUF file's `general.sampling.*` keys as `generation_config.json` text.
fn gguf_sampling_json(g: &Gguf) -> Option<String> {
    let mut fields = Vec::new();
    for (name, key) in SAMPLING_KEYS {
        let Some(x) = g.kv(key) else { continue };
        let value = if name == "top_k" {
            x.as_i64().map(|k| k.to_string())
        } else {
            x.as_f64()
                .filter(|f| f.is_finite())
                .map(|f| format!("{f:?}"))
        };
        if let Some(value) = value {
            fields.push(format!("{}:{value}", quote_json(name)));
        }
    }
    (!fields.is_empty()).then(|| format!("{{{}}}", fields.join(",")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::gguf::test_gguf::{tiny_vocab, write_gguf, Kv};

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("gaudium-mt-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A tiny byte-level GGUF vocabulary: the 256 byte tokens, "ab", and two control tokens.
    fn tiny_vocab_kvs(template: Option<&str>) -> Vec<(String, Kv)> {
        let (toks, types) = tiny_vocab(&["ab"], &["<|end|>", "<|pad|>"]);
        let mut kvs = vec![
            ("general.architecture".to_string(), Kv::Str("tiny".into())),
            ("tokenizer.ggml.model".into(), Kv::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Kv::Str("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Kv::StrArr(toks)),
            ("tokenizer.ggml.token_type".into(), Kv::I32Arr(types)),
            (
                "tokenizer.ggml.merges".into(),
                Kv::StrArr(vec!["a b".into()]),
            ),
            ("tokenizer.ggml.eos_token_id".into(), Kv::U32(257)),
            ("tokenizer.ggml.padding_token_id".into(), Kv::U32(258)),
            ("tokenizer.ggml.bos_token_id".into(), Kv::U32(9999)),
            ("tiny.context_length".into(), Kv::U32(8192)),
            ("general.sampling.temp".into(), Kv::F32(0.5)),
            ("general.sampling.top_k".into(), Kv::I32(0)),
        ];
        if let Some(t) = template {
            kvs.push(("tokenizer.chat_template".into(), Kv::Str(t.into())));
        }
        kvs
    }

    #[test]
    fn the_files_own_metadata_wins_over_the_directory() {
        // today's precedence (pinned here, not sealed: a corrected file beside the model may win
        // one day); the bounds behind it are the laws `mt_file_needs_key` / `mt_dir_needs_file`
        for in_dir in [false, true] {
            assert_eq!(v::mt_source(true, true, in_dir), MtSource::MtFromFile);
        }
        assert_eq!(v::mt_source(true, false, true), MtSource::MtFromDir);
        assert_eq!(v::mt_source(false, true, true), MtSource::MtFromDir);
    }

    #[test]
    fn a_gguf_file_gives_its_own_text_resources() {
        let d = scratch("own");
        let f = d.join("m.gguf");
        write_gguf(
            &f,
            &tiny_vocab_kvs(Some("{{ messages[0].content }}{{ eos_token }}")),
        );
        // text files beside the file are not read for what the file carries
        std::fs::write(d.join("chat_template.jinja"), "BESIDE").unwrap();
        std::fs::write(d.join("generation_config.json"), r#"{"temperature":0.1}"#).unwrap();
        let t = ModelText::open(&f).unwrap();
        assert!(t.gguf().is_some());
        let tok = t.tokenizer().unwrap();
        assert_eq!(tok.encode("ab<|end|>", true), vec![256, 257]);
        assert!(tok.is_special(257) && !tok.is_special(256));
        let (source, config) = t.chat_template();
        assert_eq!(
            source.as_deref(),
            Some("{{ messages[0].content }}{{ eos_token }}")
        );
        let config = config.unwrap();
        assert_eq!(
            config.get("eos_token").and_then(JsonValue::as_str),
            Some("<|end|>")
        );
        assert_eq!(
            config.get("pad_token").and_then(JsonValue::as_str),
            Some("<|pad|>")
        );
        // an id past the vocabulary names no token
        assert!(config.get("bos_token").is_none());
        assert_eq!(t.max_positions(), Some(8192));
        assert_eq!(
            t.generation_config().as_deref(),
            Some(r#"{"temperature":0.5,"top_k":0}"#)
        );
        // the family has no description yet: the error says so
        assert!(t.config_json().unwrap_err().contains("'tiny'"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn generation_defaults_name_the_suppressed_tokens() {
        let d = scratch("gen-suppress");
        let of = |text: &str| {
            std::fs::write(d.join("generation_config.json"), text).unwrap();
            ModelText::synthetic(d.clone()).suppressed_ids()
        };
        assert_eq!(of(r#"{"suppress_tokens":[258883,258882,258883]}"#), Ok(vec![258_882, 258_883]));
        for none in ["{}", r#"{"suppress_tokens":null}"#, r#"{"suppress_tokens":[]}"#] {
            assert_eq!(of(none), Ok(vec![]), "{none}");
        }
        for bad in [r#"{"suppress_tokens":7}"#, r#"{"suppress_tokens":[-1]}"#, r#"{"suppress_tokens":["a"]}"#] {
            assert!(of(bad).is_err(), "{bad}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn generation_defaults_name_the_end_tokens() {
        let d = scratch("gen-eos");
        let f = d.join("m.gguf");
        let kvs: Vec<_> = tiny_vocab_kvs(None)
            .into_iter()
            .filter(|(k, _)| !k.starts_with("general.sampling"))
            .collect();
        write_gguf(&f, &kvs);
        for (text, want) in [
            (r#"{"eos_token_id":[200001,200008]}"#, vec![200001, 200008]),
            (r#"{"eos_token_id":7}"#, vec![7]),
            (r#"{"eos_token_id":[7,-1,null,99999999999]}"#, vec![7]),
            (r#"{"temperature":1.0}"#, vec![]),
            ("not json", vec![]),
        ] {
            std::fs::write(d.join("generation_config.json"), text).unwrap();
            assert_eq!(ModelText::open(&f).unwrap().generation_eos_ids(), want, "{text}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn files_beside_a_gguf_fill_in_what_it_lacks() {
        let d = scratch("beside");
        let f = d.join("m.gguf");
        let kvs: Vec<_> = tiny_vocab_kvs(None)
            .into_iter()
            .filter(|(k, _)| !k.starts_with("general.sampling"))
            .collect();
        write_gguf(&f, &kvs);
        std::fs::write(d.join("chat_template.jinja"), "BESIDE").unwrap();
        std::fs::write(d.join("generation_config.json"), r#"{"temperature":0.1}"#).unwrap();
        let t = ModelText::open(&f).unwrap();
        assert_eq!(t.chat_template_source().as_deref(), Some("BESIDE"));
        assert_eq!(
            t.generation_config().as_deref(),
            Some(r#"{"temperature":0.1}"#)
        );
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_checkpoint_directory_reads_its_files() {
        let d = scratch("dir");
        std::fs::write(
            d.join("config.json"),
            r#"{"text_config":{"max_position_embeddings":40960}}"#,
        )
        .unwrap();
        std::fs::write(
            d.join("tokenizer_config.json"),
            r#"{"eos_token":"<e>","chat_template":"FROM-CONFIG"}"#,
        )
        .unwrap();
        let t = ModelText::open(&d).unwrap();
        assert!(t.gguf().is_none());
        assert_eq!(t.max_positions(), Some(40960));
        // a text config that states the limit as `model_max_length`
        std::fs::write(
            d.join("config.json"),
            r#"{"text_config":{"model_max_length":1048576}}"#,
        )
        .unwrap();
        assert_eq!(t.max_positions(), Some(1048576));
        let (source, config) = t.chat_template();
        assert_eq!(source.as_deref(), Some("FROM-CONFIG"));
        assert_eq!(
            config.unwrap().get("eos_token").and_then(JsonValue::as_str),
            Some("<e>")
        );
        // the .jinja file comes first
        std::fs::write(d.join("chat_template.jinja"), "FROM-JINJA").unwrap();
        assert_eq!(t.chat_template_source().as_deref(), Some("FROM-JINJA"));
        assert!(t.generation_config().is_none());
        assert!(t.tokenizer().err().unwrap().contains("tokenizer.json"));
        assert!(!t.uses_qwen4_protocol());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A Qwen4 layout: `tiktoken.model` and `tokenizer_config.json` (no template) at the root,
    /// the compatibility tokenizer and Jinja template in `tokenizer-compat/`.
    #[test]
    fn a_qwen4_directory_reads_its_rank_table_and_compat_template() {
        use crate::tokenizer::tiktoken::tests::{config_with, rank_table};
        let d = scratch("qwen4");
        std::fs::create_dir_all(d.join("tokenizer-compat")).unwrap();
        std::fs::write(d.join("tokenizer-compat/chat_template.jinja"), "COMPAT").unwrap();
        std::fs::write(
            d.join("tokenizer-compat/tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[("<think>", true)]),
        )
        .unwrap();
        let t = ModelText::open(&d).unwrap();
        // the compatibility tokenizer alone serves, and its template is found
        assert!(!t.tokenizer().unwrap().is_tiktoken());
        assert_eq!(t.chat_template_source().as_deref(), Some("COMPAT"));
        assert!(!t.uses_qwen4_protocol());
        std::fs::write(d.join("tiktoken.model"), rank_table(&["ab"])).unwrap();
        let cfg = config_with(&[(257, "<think>")]).replacen(
            '{',
            r#"{"tokenizer_class": "Qwen4Tokenizer", "eos_token": "<|im_end|>", "#,
            1,
        );
        std::fs::write(d.join("tokenizer_config.json"), cfg).unwrap();
        let tok = t.tokenizer().unwrap();
        assert!(tok.is_tiktoken());
        assert_eq!(tok.token_id("<think>"), Some(257));
        assert!(t.uses_qwen4_protocol());
        let (source, config) = t.chat_template();
        assert_eq!(source.as_deref(), Some("COMPAT"));
        assert_eq!(
            config.unwrap().get("eos_token").and_then(JsonValue::as_str),
            Some("<|im_end|>")
        );
        // a template at the root comes first
        std::fs::write(d.join("chat_template.jinja"), "ROOT").unwrap();
        assert_eq!(t.chat_template_source().as_deref(), Some("ROOT"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_tokenizer_naming_ids_past_the_embedding_rows_is_refused() {
        assert_eq!(check_token_rows(0, 0), Ok(()));
        assert_eq!(check_token_rows(10, 10), Ok(()));
        assert_eq!(check_token_rows(10, 12), Ok(()));
        let e = check_token_rows(11, 10).unwrap_err();
        assert!(e.contains("up to 10") && e.contains("10 rows"), "{e}");
        let d = scratch("rows");
        std::fs::write(
            d.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[("<|im_end|>", true)]),
        )
        .unwrap();
        let t = ModelText::open(&d).unwrap();
        let names = t.tokenizer().unwrap().vocab_size() as u64;
        let mut spec = ModelSpec::from_config_json(
            r#"{"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text",
            "hidden_size": 5120, "intermediate_size": 17408, "vocab_size": 248320,
            "num_hidden_layers": 64, "num_attention_heads": 24, "num_key_value_heads": 4,
            "head_dim": 256, "full_attention_interval": 4,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_conv_kernel_dim": 4}}"#,
        )
        .unwrap();
        spec.tokens = names;
        assert!(t.tokenizer_for(&spec).is_ok());
        // the added token is the last id: one row fewer and a prompt could name it. (The rows the
        // card holds behind the tokens are no rows of the checkpoint: `spec.vocab` stays.)
        spec.tokens = names - 1;
        let e = t.tokenizer_for(&spec).err().expect("refused");
        assert!(e.contains(&format!("up to {}", names - 1)), "{e}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn embedding_text_tokenization_adds_configured_special_tokens() {
        let d = scratch("embed_tok");
        std::fs::write(
            d.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]),
        )
        .unwrap();
        std::fs::write(
            d.join("tokenizer_config.json"),
            r#"{"add_bos_token": false, "add_eos_token": true, "eos_token": "<|endoftext|>"}"#,
        )
        .unwrap();
        let mt = ModelText::open(&d).unwrap();
        let tok = mt.tokenizer().unwrap();
        let eos_id = tok.token_id("<|endoftext|>").unwrap();
        assert_eq!(mt.encode_embedding_text(&tok, ""), vec![eos_id]);
        let with_eos = mt.encode_embedding_text(&tok, "<|endoftext|>");
        assert_eq!(with_eos, vec![eos_id, eos_id]);
        // a calibration text ends like a request, alone and in the chat template where there is one
        assert_eq!(mt.embedding_ids(&tok, "ab").unwrap(), [(mt.encode_embedding_text(&tok, "ab"), "embedding text")]);
        std::fs::write(d.join("chat_template.jinja"), "{% for m in messages %}<{{ m.content }}>{% endfor %}").unwrap();
        let mt = ModelText::open(&d).unwrap();
        let rows = mt.embedding_ids(&tok, "ab").unwrap();
        assert_eq!(rows.iter().map(|r| r.1).collect::<Vec<_>>(), ["embedding text", "embedding text in the chat template"]);
        assert_eq!(rows[1].0, mt.encode_embedding_text(&tok, "<ab>"));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The Qwen3 embedding checkpoints say in `tokenizer.json` alone that a text ends by a token,
    /// and name another end token in `tokenizer_config.json`.
    #[test]
    fn an_embedding_text_gets_the_tokens_of_the_tokenizers_own_template() {
        let d = scratch("embed_template");
        let vocab = crate::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true), ("<|im_end|>", true)]);
        let read = |processor: &str, config: &str| {
            let body = vocab.trim_end().strip_suffix('}').unwrap();
            assert!(!body.contains("post_processor"));
            std::fs::write(d.join("tokenizer.json"), format!("{body}, \"post_processor\": {processor}}}")).unwrap();
            std::fs::write(d.join("tokenizer_config.json"), config).unwrap();
            let mt = ModelText::open(&d).unwrap();
            let tok = mt.tokenizer().unwrap();
            let ids = ["<|endoftext|>", "<|im_end|>"].map(|t| tok.token_id(t).unwrap());
            (mt.embedding_special_tokens(&tok), ids)
        };
        let text = r#"{"Sequence": {"id": "A", "type_id": 0}}"#;
        let end = r#"{"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}}"#;
        let template = |single: &str| format!(r#"{{"type": "TemplateProcessing", "single": [{single}], "pair": []}}"#);
        let qwen = format!(r#"{{"type": "Sequence", "processors": [{{"type": "ByteLevel"}}, {}]}}"#, template(&format!("{text}, {end}")));
        let config = r#"{"add_bos_token": false, "eos_token": "<|im_end|>"}"#;
        let (got, [eos, _]) = read(&qwen, config);
        assert_eq!(got, EmbedSpecialTokens { bos: None, eos: Some(eos) });
        let (got, [bos, _]) = read(&template(&format!("{end}, {text}")), config);
        assert_eq!(got, EmbedSpecialTokens { bos: Some(bos), eos: None });
        // a template that adds nothing says so
        let asks = r#"{"add_eos_token": true, "eos_token": "<|im_end|>"}"#;
        assert_eq!(read(&template(text), asks).0, EmbedSpecialTokens::default());
        // without a template the two switches decide
        for none in ["null", r#"{"type": "ByteLevel"}"#] {
            let (got, [_, eos]) = read(none, asks);
            assert_eq!(got, EmbedSpecialTokens { bos: None, eos: Some(eos) });
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_calibration_text_is_read_as_a_request() {
        let d = scratch("request_ids");
        let specials = [("<bos>", true), ("<turn>", true)];
        std::fs::write(d.join("tokenizer.json"), crate::tokenizer::test_tokenizer_json(&specials)).unwrap();
        let ids = |config: &str| {
            std::fs::write(d.join("tokenizer_config.json"), config).unwrap();
            let mt = ModelText::open(&d).unwrap();
            let tok = mt.tokenizer().unwrap();
            let named = specials.map(|(t, _)| tok.token_id(t).unwrap());
            (mt.request_ids(&tok, "<turn>").unwrap(), named)
        };
        // no template: the begin token, as text or as an object, unless the model says it adds none
        for config in [r#"{"bos_token":"<bos>"}"#, r#"{"bos_token":{"content":"<bos>"},"add_bos_token":true}"#] {
            let (got, [bos, turn]) = ids(config);
            assert_eq!(got, (vec![bos, turn], "begin token"));
        }
        for config in [r#"{"bos_token":"<bos>","add_bos_token":false}"#, r#"{"bos_token":null}"#, "{}"] {
            let (got, [_, turn]) = ids(config);
            assert_eq!(got, (vec![turn], "raw"), "{config}");
        }
        // a byte-level tokenizer file adds nothing to a text: the begin token it names is for the
        // model that asks for it
        let plain = crate::tokenizer::test_tokenizer_json(&specials);
        let byte_level = format!("{}, \"post_processor\": {{\"type\": \"ByteLevel\"}}}}", plain.trim_end().strip_suffix('}').unwrap());
        std::fs::write(d.join("tokenizer.json"), byte_level).unwrap();
        let (got, [_, turn]) = ids(r#"{"bos_token":"<bos>"}"#);
        assert_eq!(got, (vec![turn], "raw"));
        let (got, [bos, turn]) = ids(r#"{"bos_token":"<bos>","add_bos_token":true}"#);
        assert_eq!(got, (vec![bos, turn], "begin token"));
        std::fs::write(d.join("tokenizer.json"), plain).unwrap();
        // a template says where the markers go, and nothing is added to it
        let (got, [bos, turn]) = ids(r#"{"bos_token":"<bos>","chat_template":"{{ bos_token }}<turn>{{ messages[0].content }}<turn>"}"#);
        assert_eq!(got, (vec![bos, turn, turn, turn], "chat template"));
        // a text of some length is a conversation, with the markers of the model's own turn
        assert_eq!(thirds("one two three four five six"), Some(["one two three", " four", " five six"]));
        assert_eq!(thirds("oneword"), None);
        let config = r#"{"bos_token":"<bos>","chat_template":"{% for m in messages %}{% if m.role == 'assistant' %}<bos>{% else %}<turn>{% endif %}{% endfor %}"}"#;
        std::fs::write(d.join("tokenizer_config.json"), config).unwrap();
        let mt = ModelText::open(&d).unwrap();
        let got = mt.request_ids(&mt.tokenizer().unwrap(), "one two three four five six").unwrap();
        assert_eq!(got, (vec![turn, bos, turn], "chat template, user and assistant turns"));
        let _ = std::fs::remove_dir_all(&d);
    }
}

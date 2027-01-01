//! Probes a model makes for itself (`--mind-reader` without a file, or `auto`).
//!
//! The first load of a model that has no probes of its own is a calibration:
//!
//! 1. the engine is loaded once with a capture file in place of a probes file, so the shared
//!    Direct tap hook writes the committed rows of the calibration unit there
//!    (`direct::capture`; no engine has capture code of its own);
//! 2. a built-in prompt set is answered through the engine's ordinary request path, greedy,
//!    with reasoning on and off;
//! 3. the replies label their own rows (`nic::probe_train`), the probes are trained on the host
//!    and scored on the prompts held out;
//! 4. the file is written to `<model_dir>-gaudium-pc/probes.json` with the fingerprint of the
//!    checkpoint and precision it was made for, the capture engine is closed, and the model is
//!    loaded again with its probes.
//!
//! It runs at a load and nowhere else: never between the requests of a loaded engine, never
//! inside one. A later load finds the file and reads it; a file of another checkpoint or
//! precision is never used, and is scored on the new rows before it is replaced, which says
//! whether probes carry over (BF16 to FP8, for one). The run is bounded: [`ROUNDS`] rounds of
//! [`ROUND`] prompts, [`MAX_NEW`] tokens each, [`BUDGET`] of generation, and no HBM beyond what
//! the load with the probes takes.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::direct::capture;
use crate::engine::{EngineConfig, GenEngine, GenParams};
use crate::json::{parse_json, quote_json};
use crate::logprobs::LogprobTap;
use crate::nic::insight::InsightTap;
use crate::nic::probe_train::{self as train, Outcome, Part, Reply};
use crate::nic::probes::{self, ProbeSet};
use crate::nic::{layout as fw, options, twin};
use crate::sha256::Sha256;
use crate::tokenizer::Tokenizer;

/// File name of a model's own probes in its `<model_dir>-gaudium-pc` directory.
pub const FILE_NAME: &str = "probes.json";
/// The recipe: anything that changes what a calibration writes changes this.
const RECIPE: &str = "gaudium probes calibration v1";
/// Prompts of one round: one per language, one for code, two explanations.
pub const ROUND: usize = 8;
/// Most rounds of a calibration.
pub const ROUNDS: usize = 20;
/// Reply tokens per prompt.
pub const MAX_NEW: u64 = 96;
/// Time the prompts may take, after which the rounds answered so far are trained on.
pub const BUDGET: Duration = Duration::from_secs(300);
/// Fewest rounds a calibration trains on: the first one held out, and those before it.
const MIN_ROUNDS: usize = 5;
/// The fixed-point base the rows are first read with, and the most it is raised to keep
/// saturated inputs rare ([`SATURATED`]).
const X_BASE: i32 = 128;
const X_BASE_MAX: i32 = 136;
const SATURATED: f64 = 0.001;

/// What a calibration needs of the model's text: its chat form and its tokens.
pub struct Chat<'a> {
    pub tokenizer: &'a Tokenizer,
    /// One user turn as prompt tokens, with the reasoning on or off.
    pub prompt: &'a (dyn Fn(&str, bool) -> Result<Vec<i32>, String> + 'a),
    /// The marks that open and close the model's reasoning.
    pub think_open: &'a str,
    pub think_close: &'a str,
    /// Tokens that end a reply beside the model's own.
    pub eos: &'a [i32],
}

/// How an engine is loaded with a configuration.
pub type Load<'a> = &'a (dyn Fn(&EngineConfig) -> Result<Box<dyn GenEngine>, String> + 'a);

// ---------------------------------------------------------------------------------------------
// The prompt set
// ---------------------------------------------------------------------------------------------

const LANGS: [(&str, &str, &str); 5] = [
    ("en", "Write a short paragraph in English about ", "."),
    ("de", "Schreibe einen kurzen Absatz auf Deutsch über ", "."),
    ("fr", "Écris un court paragraphe en français sur ", "."),
    ("es", "Escribe un párrafo corto en español sobre ", "."),
    ("zh", "请用中文写一小段话，主题是：", "。"),
];
const TOPICS: [[&str; ROUNDS]; 5] = [
    [
        "the tides", "a winter market", "how bread rises", "an old bicycle", "the first day at a new job", "rain on a tin roof",
        "a chess opening", "migrating birds", "a mountain hut", "the smell of a library", "a night train", "learning to swim",
        "a broken clock", "street musicians", "a vegetable garden", "the northern lights", "a harbour at dawn",
        "moving to a new city", "a favourite teacher", "a power cut",
    ],
    [
        "die Gezeiten", "einen Wintermarkt", "wie Brot aufgeht", "ein altes Fahrrad", "den ersten Tag in einer neuen Arbeit",
        "Regen auf einem Blechdach", "eine Schacheröffnung", "Zugvögel", "eine Berghütte", "den Geruch einer Bibliothek",
        "einen Nachtzug", "das Schwimmenlernen", "eine kaputte Uhr", "Straßenmusiker", "einen Gemüsegarten", "das Nordlicht",
        "einen Hafen im Morgengrauen", "den Umzug in eine neue Stadt", "einen Lieblingslehrer", "einen Stromausfall",
    ],
    [
        "les marées", "un marché d'hiver", "comment le pain lève", "un vieux vélo", "le premier jour dans un nouveau travail",
        "la pluie sur un toit de tôle", "une ouverture aux échecs", "les oiseaux migrateurs", "un refuge de montagne",
        "l'odeur d'une bibliothèque", "un train de nuit", "apprendre à nager", "une horloge cassée", "les musiciens de rue",
        "un potager", "les aurores boréales", "un port à l'aube", "déménager dans une nouvelle ville", "un professeur préféré",
        "une panne de courant",
    ],
    [
        "las mareas", "un mercado de invierno", "cómo sube el pan", "una bicicleta vieja", "el primer día en un trabajo nuevo",
        "la lluvia sobre un techo de chapa", "una apertura de ajedrez", "las aves migratorias", "un refugio de montaña",
        "el olor de una biblioteca", "un tren nocturno", "aprender a nadar", "un reloj roto", "los músicos callejeros", "un huerto",
        "la aurora boreal", "un puerto al amanecer", "mudarse a una ciudad nueva", "un profesor favorito", "un apagón",
    ],
    [
        "潮汐", "冬天的集市", "面包为什么会发起来", "一辆旧自行车", "新工作的第一天", "雨打在铁皮屋顶上", "一种国际象棋开局", "候鸟",
        "山里的小屋", "图书馆的气味", "夜行列车", "学游泳", "一只坏掉的钟", "街头艺人", "一片菜园", "北极光", "黎明的港口",
        "搬到一座新城市", "最喜欢的老师", "一次停电",
    ],
];
const CODE_LANGS: [&str; 8] = ["Python", "Rust", "C", "JavaScript", "Go", "SQL", "Bash", "Java"];
const CODE_TASKS: [&str; 12] = [
    "reverses a linked list",
    "counts the words in a text file",
    "checks whether a string is a palindrome",
    "merges two sorted arrays",
    "parses a CSV line with quoted fields",
    "computes the n-th Fibonacci number without recursion",
    "finds the longest common prefix of a list of strings",
    "implements a small LRU cache",
    "validates an IPv4 address",
    "bins numbers into a histogram",
    "removes duplicates from a list while keeping the order",
    "converts a Roman numeral to an integer",
];
const EXPLAIN: [&str; ROUNDS] = [
    "how a hash map handles collisions",
    "what a race condition is",
    "the difference between a process and a thread",
    "how binary search works",
    "what tail recursion is",
    "how a bloom filter works",
    "what an index does in a database",
    "how TLS agrees on a key",
    "why floating point addition is not associative",
    "what a memory leak is",
    "how garbage collection finds dead objects",
    "what backpressure means in a stream",
    "how a compiler uses a symbol table",
    "what a deadlock is",
    "how public-key signatures are checked",
    "why caches use eviction policies",
    "what a checksum protects against",
    "how a load balancer spreads requests",
    "what idempotent means for an API call",
    "how version control merges two branches",
];

/// Prompt `index` of the set: its text, the language it asks the answer in, and whether it is
/// answered with the model's reasoning on. Every round holds one prompt per language, one for
/// code and two explanations, half of them with reasoning, so any prefix of whole rounds is
/// balanced.
pub fn prompt(index: usize) -> (String, Option<&'static str>, bool) {
    let (round, slot) = (index / ROUND, index % ROUND);
    let think = (round + slot) % 2 == 1;
    let (text, asked) = match slot {
        0..=4 => {
            let (tag, lead, tail) = LANGS[slot];
            (format!("{lead}{}{tail}", TOPICS[slot][round % ROUNDS]), Some(tag))
        }
        5 => (
            format!(
                "Write a {} function that {}. Give only the code in one code block, then one sentence about its running time.",
                CODE_LANGS[(round * 3 + round / CODE_TASKS.len()) % CODE_LANGS.len()],
                CODE_TASKS[round % CODE_TASKS.len()]
            ),
            None,
        ),
        6 => (
            format!(
                "Explain {} in two short paragraphs, and include one small code example in a code block between them.",
                EXPLAIN[round % EXPLAIN.len()]
            ),
            None,
        ),
        _ => (
            format!("Explain {} to a beginner in plain English, without any code.", EXPLAIN[(round + ROUNDS / 2) % EXPLAIN.len()]),
            None,
        ),
    };
    (text, asked, think)
}

/// The part a prompt's rows are in: every fifth round is held out, and one round in five of the
/// others chooses the weight decay. The split is by prompt, never by token.
pub fn part(prompt: u32) -> Part {
    match (prompt as usize / ROUND) % 5 {
        4 => Part::HeldOut,
        2 => Part::Validate,
        _ => Part::Train,
    }
}

// ---------------------------------------------------------------------------------------------
// The file
// ---------------------------------------------------------------------------------------------

/// Where a model's own probes are kept.
pub fn cache_path(model_dir: &Path) -> PathBuf {
    crate::engine::fp8_pack::default_fp8_dir(model_dir).join(FILE_NAME)
}

/// What a probes file was made for: the checkpoint (its configuration, tokenizer and weight
/// shards, as a resumable learning file binds them), the precision it runs at with its
/// activation scales, and this recipe. A file with another value is never used.
// TODO(proof #1217): two loads share a probes file only when their checkpoint,
// precision, K/V type and activation scales are the same.
pub fn fingerprint(cfg: &EngineConfig) -> Result<String, String> {
    let mut h = Sha256::new();
    h.update_str(RECIPE);
    h.update_u64(ROUND as u64);
    h.update_u64(MAX_NEW);
    h.update_str(&format!("{:?}|{:?}", cfg.precision, cfg.kv_dtype));
    crate::dfusion::checkpoint_fingerprint(&cfg.model_dir, &mut h, true)
        .map_err(|e| format!("fingerprint {}: {e}", cfg.model_dir.display()))?;
    act_table(cfg, &mut h)?;
    Ok(h.finalize_hex())
}

/// The activation-scale table in a fingerprint: the one the load reads, wherever it is found
/// (the setting, `GAUDIUM_FP8_ACT`, or the default place beside the model). A BF16 load reads
/// none. A load with FP8 dense matrices cannot run without one. FP8 experts alone run without it,
/// and `auto` takes FP8 only for a quantised checkpoint, so for both it counts when there is one.
// TODO(proof #1217): every byte of the table an FP8 load reads is in its fingerprint.
fn act_table(cfg: &EngineConfig, h: &mut Sha256) -> Result<(), String> {
    use crate::engine::fp8_graph::WeightPrecision;
    let table = crate::engine::fp8_pack::act_path_of(cfg);
    let precision = crate::engine::model_spec(&cfg.model_dir).map_or(cfg.precision, |s| cfg.precision.form(s.family));
    match (precision, std::fs::read(&table)) {
        (WeightPrecision::Bf16 | WeightPrecision::Lbf16, _) => {}
        (_, Ok(bytes)) => h.update(&bytes),
        (WeightPrecision::Auto | WeightPrecision::HybridMoeFp8, Err(_)) => {}
        (_, Err(e)) => return Err(format!("read {}: {e}", table.display())),
    }
    Ok(())
}

/// Where the probes of another precision or checkpoint of the same model directory rest once a
/// newer calibration has taken [`cache_path`]: named by the fingerprint they were made for, so
/// a server that loads one checkpoint at two precisions calibrates each once.
pub fn keyed_path(cache: &Path, key: &str) -> PathBuf {
    let short = key.get(..12).unwrap_or(key);
    cache.with_file_name(format!("probes.{short}.json"))
}

/// The file among `cache` and its keyed sibling that was made for `key`, if either was.
// TODO(proof #1217): a probes file is chosen only when the fingerprint it records
// equals the load's own.
fn fresh(cache: &Path, key: &str) -> Option<PathBuf> {
    [cache.to_path_buf(), keyed_path(cache, key)]
        .into_iter()
        .find(|path| read(path).is_ok_and(|(_, made_for)| made_for.as_deref() == Some(key)))
}

/// Why the probes in `file`, named for every model, are not those of `cfg`'s model of `units`
/// layers and hidden rows of `hidden` values: they do not fit it, or they were calibrated for
/// another checkpoint or precision. A file made by hand names no checkpoint and is taken where
/// it fits.
// TODO(proof #1217): a file is some model's only if its layer and row width are the
// model's, and its fingerprint, where it records one, is the load's own.
pub fn foreign(cfg: &EngineConfig, file: &Path, hidden: u64, units: u64) -> Result<Option<String>, String> {
    let (set, made_for) = read(file)?;
    if set.hidden != hidden || set.layer >= units {
        return Ok(Some(format!(
            "its probes are for layer {} and hidden rows of {} values, this model has {units} layers and rows of {hidden}",
            set.layer, set.hidden
        )));
    }
    Ok(match made_for {
        Some(key) if fingerprint(cfg).ok().as_ref() != Some(&key) => Some("it was calibrated for another checkpoint or precision".into()),
        _ => None,
    })
}

/// Moves the file a new calibration replaces out of its way: one made for another
/// fingerprint to its keyed name, one made by hand to `probes.previous.json`.
fn set_aside(cache: &Path) -> Result<(), String> {
    let Ok((_, made_for)) = read(cache) else {
        return Ok(());
    };
    let to = match made_for {
        Some(key) => keyed_path(cache, &key),
        None => cache.with_file_name("probes.previous.json"),
    };
    std::fs::rename(cache, &to).map_err(|e| format!("keep {} as {}: {e}", cache.display(), to.display()))?;
    // neither path holds what this process read from it
    probes::forget(cache);
    probes::forget(&to);
    Ok(())
}

/// The probes at `path` and the fingerprint they were made for (`None`: made by hand).
fn read(path: &Path) -> Result<(ProbeSet, Option<String>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let set = ProbeSet::parse(&text)?;
    let made_for = parse_json(&text)
        .ok()
        .and_then(|v| v.get("calibration")?.get("fingerprint")?.as_str().map(str::to_string));
    Ok((set, made_for))
}

/// How a calibration went, as its file records it.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    pub fingerprint: String,
    pub precision: String,
    pub unit: u64,
    pub prompts: usize,
    pub rows: usize,
    pub seconds: f64,
    pub train_seconds: f64,
    pub saturated: f64,
    /// Every probe by name: kept, dropped or skipped, with its held-out numbers.
    pub probes: Vec<(String, String, Option<train::Score>)>,
    /// The probes this file replaced, scored on the new rows (name, score).
    pub previous: Vec<(String, Option<train::Score>)>,
}

fn score_json(s: &Option<train::Score>) -> String {
    match s {
        Some(s) => format!(
            "{{\"rows\":{},\"positive\":{:.4},\"accuracy\":{:.4},\"baseline\":{:.4},\"auc\":{:.4}}}",
            s.rows, s.positive, s.accuracy, s.baseline, s.auc
        ),
        None => "null".into(),
    }
}

/// The probes file: the trained set and how it was made.
pub fn file_json(set: &ProbeSet, report: &Report) -> String {
    let probes: Vec<String> = set
        .probes
        .iter()
        .map(|p| {
            let bytes: Vec<u8> = p.weights.iter().map(|&w| w as u8).collect();
            format!(
                " {{\"name\":{},\"title\":{},\"applies_to\":{},\"what\":{},\"unit\":{:e},\"bias\":{:e},\"weights\":\"{}\",\"held_out\":{{\"rows\":{},\"accuracy\":{:.4},\"baseline\":{:.4},\"auc\":{:.4}}}}}",
                quote_json(&p.name),
                quote_json(&p.title),
                quote_json(&p.applies_to),
                quote_json(&p.what),
                p.unit,
                p.bias,
                crate::vision::media::base64_encode(&bytes),
                p.held_out.rows,
                p.held_out.accuracy,
                p.held_out.baseline,
                p.held_out.auc
            )
        })
        .collect();
    let outcomes: Vec<String> = report
        .probes
        .iter()
        .map(|(name, outcome, score)| {
            format!("  {{\"name\":{},\"outcome\":{},\"held_out\":{}}}", quote_json(name), quote_json(outcome), score_json(score))
        })
        .collect();
    let previous: Vec<String> = report
        .previous
        .iter()
        .map(|(name, score)| format!("  {{\"name\":{},\"on_these_rows\":{}}}", quote_json(name), score_json(score)))
        .collect();
    format!(
        "{{\"format\":\"{}\",\"model\":{},\"layer\":{},\"hidden\":{},\"x_base\":{},\n\"calibration\":{{\"fingerprint\":{},\"precision\":{},\"prompts\":{},\"rows\":{},\"seconds\":{:.1},\"train_seconds\":{:.1},\"saturated\":{:.6},\n \"probes\":[\n{}\n ],\n \"previous\":[\n{}\n ]}},\n\"probes\":[\n{}\n]}}\n",
        probes::FORMAT,
        quote_json(&set.model),
        set.layer,
        set.hidden,
        set.x_base,
        quote_json(&report.fingerprint),
        quote_json(&report.precision),
        report.prompts,
        report.rows,
        report.seconds,
        report.train_seconds,
        report.saturated,
        outcomes.join(",\n"),
        previous.join(",\n"),
        probes.join(",\n")
    )
}

fn write_private(path: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    let _ = std::fs::remove_file(&tmp);
    let done = (|| -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, path)
    })();
    // a set this process read from `path` earlier is not the file's any more
    probes::forget(path);
    done.map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("write {}: {e}", path.display())
    })
}

// ---------------------------------------------------------------------------------------------
// The run
// ---------------------------------------------------------------------------------------------

/// The base the rows are read with: the first from [`X_BASE`] up at which few inputs saturate.
// TODO(proof #1217): the base stays inside what a probes file may name (0..=255).
fn choose_x_base(rows: &[u8]) -> (i32, f64) {
    let mut last = (X_BASE, 1.0);
    for base in X_BASE..=X_BASE_MAX {
        let mut sat = 0u64;
        for pair in rows.chunks_exact(2) {
            sat += u64::from(twin::dec16(u16::from_le_bytes([pair[0], pair[1]]), base, fw::X_MAX_SHIFT).1);
        }
        last = (base, sat as f64 / (rows.len() / 2).max(1) as f64);
        if last.1 <= SATURATED {
            break;
        }
    }
    last
}

/// Whether a reply to `prompt` begins inside the reasoning: the prompt's last mark opens it.
fn starts_reasoning(prompt: &[u8], open: &[u8], close: &[u8]) -> bool {
    let last = |mark: &[u8]| (!mark.is_empty()).then(|| prompt.windows(mark.len()).rposition(|w| w == mark)).flatten();
    match (last(open), last(close)) {
        (Some(o), Some(c)) => o > c,
        (Some(_), None) => true,
        _ => false,
    }
}

/// Why a calibration gave no file.
#[derive(Debug, PartialEq)]
enum Miss {
    /// A stop was requested (SIGINT or SIGTERM). Replies may have been cut short, so nothing
    /// is trained, nothing is written and no failure is recorded.
    Stopped,
    Failed(String),
}

impl From<String> for Miss {
    fn from(why: String) -> Self {
        Self::Failed(why)
    }
}

impl From<&str> for Miss {
    fn from(why: &str) -> Self {
        Self::Failed(why.to_string())
    }
}

/// What a load that was stopped while it made its probes fails with.
const STOPPED: &str = "a stop was requested while the model's probes were being made";

struct Captured {
    hidden: usize,
    /// Raw BF16 rows, their prompts and labels.
    rows: Vec<u8>,
    prompt: Vec<u32>,
    labels: Vec<train::Labels>,
    prompts: usize,
    seconds: f64,
    /// Why "uncertain" has no labels, if the engine reports no token probabilities.
    no_logprobs: Option<String>,
}

fn answer(
    engine: &mut dyn GenEngine,
    chat: &Chat<'_>,
    ids: &[i32],
    logprobs: bool,
) -> Result<(Vec<i32>, Vec<Option<f64>>), String> {
    let queue = Arc::new(Mutex::new(VecDeque::new()));
    let tap = InsightTap::default();
    let params = GenParams {
        max_new: MAX_NEW,
        temperature: 0.0,
        cache_prompt: false,
        extra_eos_ids: chat.eos.to_vec(),
        logprobs: logprobs.then(|| LogprobTap { queue: Arc::clone(&queue), ..LogprobTap::new(0) }),
        // a request that asks for readouts is one the shared tap hook follows
        insight: Some(tap.clone()),
        ..GenParams::default()
    };
    let mut tokens = Vec::new();
    engine.generate_cancellable(ids, &params, None, &mut |t| tokens.push(t))?;
    let _ = tap.drain();
    let given: Vec<_> = queue.lock().unwrap_or_else(std::sync::PoisonError::into_inner).drain(..).collect();
    // one entry per reply token, in order, or none is trusted
    let lps = if given.len() == tokens.len() && given.iter().zip(&tokens).all(|(g, &t)| g.token == t) {
        given.iter().map(|g| Some(g.logprob)).collect()
    } else {
        vec![None; tokens.len()]
    };
    Ok((tokens, lps))
}

// TODO(proof #1217): no reply that began before a stop request and ended after it
// reaches the trainer.
fn capture_rows(engine: &mut dyn GenEngine, chat: &Chat<'_>, file: &Path, stop: &dyn Fn() -> bool) -> Result<Captured, Miss> {
    if !file.exists() {
        return Err("this load keeps no rows for probes: the mind reader is off for this model".into());
    }
    // (the load that just finished began the file; anything in it is of no request of ours)
    let mut reader = capture::Reader::open(file)?;
    reader.take()?;
    let hidden = reader.hidden as usize;
    let mut out = Captured { hidden, rows: Vec::new(), prompt: Vec::new(), labels: Vec::new(), prompts: 0, seconds: 0.0, no_logprobs: None };
    let (open, close) = (chat.think_open.as_bytes(), chat.think_close.as_bytes());
    let start = Instant::now();
    let mut logprobs = true;
    let mut last_request = None;
    for index in 0..ROUNDS * ROUND {
        if stop() {
            return Err(Miss::Stopped);
        }
        if start.elapsed() >= BUDGET {
            eprintln!("[gaudium] mind reader calibration: the {} s budget ended after {index} prompts", BUDGET.as_secs());
            break;
        }
        let _busy = crate::live_report::busy(format!("calibrating probes: prompt {} of {}", index + 1, ROUNDS * ROUND));
        let (text, asked, think) = prompt(index);
        let ids = (chat.prompt)(&text, think)?;
        let prompt_text: Vec<u8> = ids.iter().flat_map(|&t| chat.tokenizer.token_bytes(t).iter().copied()).collect();
        let lead = &prompt_text[prompt_text.len().saturating_sub(open.len().max(close.len()))..];
        let starts = starts_reasoning(&prompt_text, open, close);
        let answered = match answer(engine, chat, &ids, logprobs) {
            // an engine without a probability readout is asked again without one, once
            Err(why) if logprobs && index == 0 && !engine.is_poisoned() && !stop() => {
                eprintln!("[gaudium] mind reader calibration: no token probabilities from this engine ({why}); the 'uncertain' probe is skipped");
                out.no_logprobs = Some(why);
                logprobs = false;
                answer(engine, chat, &ids, false)
            }
            other => other,
        };
        // a stop ends a reply early, as a success or as an error: either way it is not a reply
        if stop() {
            return Err(Miss::Stopped);
        }
        let (tokens, lps) = answered?;
        let pieces: Vec<Vec<u8>> = tokens.iter().map(|&t| chat.tokenizer.token_bytes(t).to_vec()).collect();
        let labels = train::label_reply(&Reply {
            pieces: &pieces,
            logprobs: &lps,
            starts_reasoning: starts,
            lead,
            think_open: open,
            think_close: close,
            asked,
        });
        // rows are of this reply only if they carry its request's number: the newest one, and
        // newer than the last reply's (a row that arrives late is dropped, never mislabelled)
        let records = reader.take()?;
        let newest = records.iter().map(|r| r.request).max();
        for record in records.iter().filter(|r| Some(r.request) == newest && last_request.is_none_or(|l| r.request > l)) {
            for (i, row) in record.rows.chunks_exact(2 * hidden).enumerate() {
                // (a row past the reply's last token is of a token the reply does not have)
                let Some(l) = usize::try_from(record.gen_from).ok().and_then(|g| labels.get(g + i)) else { continue };
                out.rows.extend_from_slice(row);
                out.prompt.push(index as u32);
                out.labels.push(*l);
            }
        }
        last_request = newest.max(last_request);
        out.prompts = index + 1;
        crate::live_report::note_progress();
        if (index + 1) % ROUND == 0 {
            eprintln!(
                "[gaudium] mind reader calibration: {} of {} prompts, {} rows, {:.0} s",
                index + 1,
                ROUNDS * ROUND,
                out.prompt.len(),
                start.elapsed().as_secs_f64()
            );
        }
    }
    out.seconds = start.elapsed().as_secs_f64();
    Ok(out)
}

/// Trains on what was captured: the probe set, if any probe was kept, and the report.
fn train_on(c: &Captured, model: &str, unit: u64, key: &str, precision: &str, previous: Option<&ProbeSet>) -> Result<(Option<ProbeSet>, Report), String> {
    if c.prompts < MIN_ROUNDS * ROUND || c.prompt.is_empty() {
        return Err(format!(
            "only {} of the {} prompts a calibration needs at least were answered in its {} s",
            c.prompts,
            MIN_ROUNDS * ROUND,
            BUDGET.as_secs()
        ));
    }
    let started = Instant::now();
    let (x_base, _) = choose_x_base(&c.rows);
    let mut data = train::Data::new(c.hidden);
    for (i, row) in c.rows.chunks_exact(2 * c.hidden).enumerate() {
        data.push(row, x_base, c.prompt[i], c.labels[i])?;
    }
    let saturated = data.saturated as f64 / (data.rows() * c.hidden).max(1) as f64;
    let outcomes = train::train(&data, &part);
    let set = train::probe_set(model, unit, c.hidden as u64, x_base, &outcomes);
    let probes = outcomes
        .iter()
        .zip(train::NAMES)
        .map(|(o, name)| match o {
            Outcome::Kept(t) => (name.to_string(), "kept".to_string(), Some(t.held_out.clone())),
            Outcome::Dropped(t) => (name.to_string(), "dropped: no better than the trivial guess".to_string(), Some(t.held_out.clone())),
            Outcome::Skipped(why) => {
                let why = match (&c.no_logprobs, name) {
                    (Some(_), "uncertain") => "the engine reports no token probabilities".to_string(),
                    _ => why.clone(),
                };
                (name.to_string(), format!("skipped: {why}"), None)
            }
        })
        .collect();
    // probes of another checkpoint or precision, on these rows: every row is new to them
    let previous = previous
        .filter(|p| p.hidden as usize == c.hidden && p.layer == unit)
        .map(|old| {
            let mut theirs = train::Data::new(c.hidden);
            for (i, row) in c.rows.chunks_exact(2 * c.hidden).enumerate() {
                theirs.push(row, old.x_base, c.prompt[i], c.labels[i])?;
            }
            Ok::<_, String>(
                old.probes
                    .iter()
                    .map(|p| {
                        let score = train::NAMES.iter().position(|n| *n == p.name).and_then(|label| {
                            let rows: Vec<u32> = (0..theirs.rows() as u32)
                                .filter(|&i| theirs.labels[i as usize][label] != train::UNKNOWN && part(theirs.prompt[i as usize]) == Part::HeldOut)
                                .collect();
                            train::score(&theirs, &rows, label, &p.weights, p.unit, p.bias)
                        });
                        (p.name.clone(), score)
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .transpose()?
        .unwrap_or_default();
    let report = Report {
        fingerprint: key.to_string(),
        precision: precision.to_string(),
        unit,
        prompts: c.prompts,
        rows: data.rows(),
        seconds: c.seconds,
        train_seconds: started.elapsed().as_secs_f64(),
        saturated,
        probes,
        previous,
    };
    Ok((set, report))
}

fn print(report: &Report) {
    eprintln!(
        "[gaudium] mind reader calibration: {} rows of {} prompts in {:.0} s, trained in {:.1} s ({:.3} % of the inputs saturate)",
        report.rows,
        report.prompts,
        report.seconds,
        report.train_seconds,
        100.0 * report.saturated
    );
    let line = |s: &Option<train::Score>| match s {
        Some(s) => format!("{} held-out rows, accuracy {:.1} % (baseline {:.1} %), AUC {:.3}", s.rows, 100.0 * s.accuracy, 100.0 * s.baseline, s.auc),
        None => "not scored".to_string(),
    };
    for (name, outcome, score) in &report.probes {
        eprintln!("[gaudium]   {name}: {outcome}; {}", line(score));
    }
    for (name, score) in &report.previous {
        eprintln!("[gaudium]   previous file's {name} on these rows: {}", line(score));
    }
}

/// Removes a capture when its run ends, however it ends.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn calibrate(cfg: &EngineConfig, chat: &Chat<'_>, open: Load<'_>, cache: &Path, key: &str, stop: &dyn Fn() -> bool) -> Result<(), Miss> {
    // once a stop is requested nothing else is opened, trained or written, and whatever
    // failed after it is the stop's doing
    let stopped = |miss: Miss| if stop() { Miss::Stopped } else { miss };
    if stop() {
        return Err(Miss::Stopped);
    }
    let dir = cache.parent().ok_or("no directory for the model's probes")?;
    std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    let previous = read(cache).ok().map(|(set, _)| set);
    let file = dir.join(probes::CAPTURE_NAME);
    // the unit and row width the load will capture: its own plan decides them, so the file is
    // made for exactly those
    // TODO(proof #1217): rows are captured on one lane, however many the model serves.
    let mut capture_cfg = EngineConfig { lanes: 1, ..cfg.clone() };
    capture_cfg.probes_file = Some(file.clone());
    // (probes belong to the checkpoint, so they are not made from edited weights)
    (capture_cfg.weight_patch, capture_cfg.live_patches) = (None, Vec::new());
    eprintln!(
        "[gaudium] mind reader: no probes for this checkpoint and precision at {}; calibrating at this load (at most {} prompts, {} s)",
        cache.display(),
        ROUNDS * ROUND,
        BUDGET.as_secs()
    );
    let _scratch = Scratch(file.clone());
    let _ = std::fs::remove_file(&file);
    let mut engine = open(&capture_cfg).map_err(|why| stopped(why.into()))?;
    let model = cfg.model_dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let captured = capture_rows(&mut *engine, chat, &file, stop);
    // the capture engine is closed before anything else opens the card
    let teardown = engine.teardown_status();
    let poisoned = engine.is_poisoned();
    drop(engine);
    if let Some(why) = teardown.and_then(|t| t.lock().unwrap_or_else(std::sync::PoisonError::into_inner).clone()) {
        return Err(stopped(format!("the calibration engine did not close cleanly: {why}").into()));
    }
    let captured = captured.map_err(stopped)?;
    if stop() {
        return Err(Miss::Stopped);
    }
    if poisoned {
        return Err("the calibration engine failed".into());
    }
    let unit = capture::Reader::open(&file)?.unit;
    let (set, report) = train_on(&captured, &model, unit, key, &format!("{:?}", cfg.precision), previous.as_ref())?;
    print(&report);
    let set = set.ok_or("no probe beat the trivial guess on the held-out prompts")?;
    if stop() {
        return Err(Miss::Stopped);
    }
    set_aside(cache)?;
    write_private(cache, &file_json(&set, &report))?;
    eprintln!("[gaudium] mind reader: wrote {} probes of unit {unit} to {}", set.probes.len(), cache.display());
    Ok(())
}

/// `cfg` with the probes file an automatic mind reader (`--mind-reader auto`) runs with: the
/// file made for this checkpoint and precision, which `make` writes when there is none. A
/// calibration that fails leaves the model without the mind reader, and says why: the reason is
/// the load's, as for any feature a model cannot take, and it is not tried again in this process.
/// A calibration that was stopped is `Err`: it leaves no file and no recorded failure.
/// Checks a named probes file (`--mind-reader <file>` or `--mind-reader <id>=<file>`) against
/// `cfg`'s checkpoint fingerprint (#1283):
/// - Matching fingerprint: kept as-is.
/// - Mismatched fingerprint: refused with an unavailable note so the model still loads without the
///   mind reader.
/// - No fingerprint (older/hand-built file): accepted, logging that its origin is unknown.
// TODO(proof #1217): a named probes file with a mismatched checkpoint fingerprint is never kept,
// and an un-fingerprinted file is accepted with unknown origin.
pub fn check_named_probes(cfg: &EngineConfig) -> EngineConfig {
    let mut resolved = cfg.clone();
    let Some(path) = cfg.probes_file.as_deref() else {
        return resolved;
    };
    if options::probes_auto(path)
        || options::probes_off(path)
        || probes::capture_request(path)
        || probes::failure_recorded(path)
    {
        return resolved;
    }
    let Ok(set) = probes::load(path) else {
        return resolved;
    };
    match set.fingerprint.as_deref() {
        Some(made_for) => {
            if fingerprint(cfg).ok().as_deref() != Some(made_for) {
                let why = format!(
                    "{} was calibrated for another checkpoint or precision",
                    path.display()
                );
                options::note_unavailable(options::PROBES_FLAG, why);
                resolved.probes_file = None;
            }
        }
        None => {
            eprintln!(
                "[gaudium] mind reader: {} has no checkpoint fingerprint; origin is unknown",
                path.display()
            );
        }
    }
    resolved
}

fn settle(id: Option<&str>, cfg: &EngineConfig, make: impl FnOnce(&Path, &str) -> Result<(), Miss>) -> Result<EngineConfig, String> {
    let mut resolved = cfg.clone();
    if !cfg.probes_file.as_deref().is_some_and(options::probes_auto) {
        return Ok(check_named_probes(&resolved));
    }
    let cache = cache_path(&cfg.model_dir);
    let failed = cache.with_file_name(probes::FAILED_NAME);
    if probes::failure_recorded(&failed) {
        resolved.probes_file = Some(failed);
        return Ok(resolved);
    }
    let ready = (|| -> Result<PathBuf, Miss> {
        let key = fingerprint(cfg)?;
        let file = match fresh(&cache, &key) {
            Some(file) => file,
            None => {
                make(&cache, &key)?;
                cache.clone()
            }
        };
        probes::load(&file)?;
        Ok(file)
    })();
    match ready {
        Ok(file) => {
            probes::set_calibrated(id, &file);
            resolved.probes_file = Some(file);
        }
        Err(Miss::Stopped) => return Err(STOPPED.to_string()),
        Err(Miss::Failed(why)) => {
            eprintln!("[gaudium] mind reader: no probes for this model: {why}");
            probes::set_failure(&failed, format!("this model has no calibrated probes: {why}"));
            resolved.probes_file = Some(failed);
        }
    }
    Ok(resolved)
}

/// Loads `cfg`'s engine. A model that makes its own probes (`--mind-reader auto`) is loaded
/// with the file made for this checkpoint and precision; if there is none, this load makes it
/// first (see [`settle`]). `chat`: the model's chat form, or why this load cannot calibrate.
/// A stop request (`cfg.load_stop`: a signal, an unload or a model switch) during the calibration fails the load: nothing is
/// written, and the engine is not opened again.
pub fn load(id: Option<&str>, cfg: &EngineConfig, chat: Result<&Chat<'_>, &str>, open: Load<'_>) -> Result<Box<dyn GenEngine>, String> {
    load_until(id, cfg, chat, open, &|| cfg.load_stop.asked())
}

/// [`load`] with the stop request given.
// TODO(proof #1217): a load whose calibration saw a stop request opens no engine
// after it.
fn load_until(id: Option<&str>, cfg: &EngineConfig, chat: Result<&Chat<'_>, &str>, open: Load<'_>, stop: &dyn Fn() -> bool) -> Result<Box<dyn GenEngine>, String> {
    let mut made = false;
    let resolved = settle(id, cfg, |cache, key| {
        if stop() {
            return Err(Miss::Stopped);
        }
        calibrate(cfg, chat?, open, cache, key, stop)?;
        made = true;
        // what the capture load left off is not what the model is served without
        options::begin_load();
        Ok(())
    })?;
    if made && stop() {
        return Err(STOPPED.to_string());
    }
    open(&resolved)
}

/// `cfg` for a load that reads calibrated probes but makes none (`why`: the reason it makes
/// none, given when there are none for this checkpoint and precision).
pub fn cached(id: Option<&str>, cfg: &EngineConfig, why: &str) -> EngineConfig {
    // (a load that makes nothing is never stopped while making)
    settle(id, cfg, |_, _| Err(Miss::Failed(why.to_string()))).unwrap_or_else(|_| cfg.clone())
}

// (the tests that drive a calibration with an engine of their own)
#[cfg(test)]
#[path = "calibrate_tests.rs"]
mod driven_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::JsonValue;

    #[test]
    fn every_round_is_balanced_and_no_prompt_repeats() {
        let mut seen = std::collections::BTreeSet::new();
        for round in 0..ROUNDS {
            let prompts: Vec<_> = (0..ROUND).map(|slot| prompt(round * ROUND + slot)).collect();
            let asked: Vec<_> = prompts.iter().filter_map(|p| p.1).collect();
            assert_eq!(asked, ["en", "de", "fr", "es", "zh"]);
            assert_eq!(prompts.iter().filter(|p| p.2).count(), ROUND / 2, "half of a round reasons");
            assert!(prompts[5].0.contains("code block") && prompts[6].0.contains("code example") && prompts[7].0.contains("without any code"));
            for p in prompts {
                assert!(seen.insert(p.0), "a prompt repeats in round {round}");
            }
        }
        // a slot reasons in every other round, so each kind is seen both ways
        assert_ne!(prompt(0).2, prompt(ROUND).2);
    }

    #[test]
    fn the_split_is_by_prompt_and_every_fifth_round_is_held_out() {
        let parts: Vec<Part> = (0..ROUNDS as u32).map(|r| part(r * ROUND as u32)).collect();
        assert_eq!(&parts[..5], &[Part::Train, Part::Train, Part::Validate, Part::Train, Part::HeldOut]);
        assert_eq!(parts.iter().filter(|p| **p == Part::HeldOut).count(), ROUNDS / 5);
        for p in 0..(ROUNDS * ROUND) as u32 {
            assert_eq!(part(p), part(p - p % ROUND as u32), "a round is on one side");
        }
        // the fewest rounds a calibration trains on end with the first held-out round
        assert_eq!(part(((MIN_ROUNDS - 1) * ROUND) as u32), Part::HeldOut);
    }

    #[test]
    fn a_reply_begins_in_the_reasoning_when_the_prompt_opened_it() {
        assert!(starts_reasoning(b"<|im_start|>assistant\n<think>\n", b"<think>", b"</think>"));
        assert!(!starts_reasoning(b"<|im_start|>assistant\n<think>\n\n</think>\n\n", b"<think>", b"</think>"));
        assert!(!starts_reasoning(b"<|im_start|>assistant\n", b"<think>", b"</think>"));
        assert!(!starts_reasoning(b"<think>", b"", b""));
    }

    fn bf16(v: f32) -> [u8; 2] {
        ((v.to_bits() >> 16) as u16).to_le_bytes()
    }

    #[test]
    fn the_base_rises_until_few_inputs_saturate() {
        let small: Vec<u8> = (0..4000).flat_map(|i| bf16(if i % 2 == 0 { 0.5 } else { -3.0 })).collect();
        assert_eq!(choose_x_base(&small), (X_BASE, 0.0));
        // one unit is 2^(base - 134): 2047 units are just under 32 at base 128
        let large: Vec<u8> = (0..4000).flat_map(|i| bf16(if i % 2 == 0 { 100.0 } else { -3.0 })).collect();
        let (base, sat) = choose_x_base(&large);
        assert!(base == X_BASE + 2 && sat == 0.0, "{base} {sat}");
        let huge: Vec<u8> = (0..4000).flat_map(|_| bf16(1e9)).collect();
        assert_eq!(choose_x_base(&huge), (X_BASE_MAX, 1.0));
    }

    /// Rows whose first value says "code", and a second set shifted so that old probes miss.
    fn captured(prompts: usize, flip: bool) -> Captured {
        let hidden = 12;
        let mut c = Captured { hidden, rows: Vec::new(), prompt: Vec::new(), labels: Vec::new(), prompts, seconds: 1.0, no_logprobs: None };
        let mut seed = 11u64;
        for p in 0..prompts {
            for t in 0..40 {
                let yes = (p + t) % 2 == 0;
                for k in 0..hidden {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let noise = ((seed >> 40) % 2000) as f32 / 1000.0 - 1.0;
                    let v = if k == 0 { if yes != flip { 3.0 } else { -3.0 } } else { noise };
                    c.rows.extend_from_slice(&bf16(v));
                }
                let mut labels = [train::UNKNOWN; train::NAMES.len()];
                labels[1] = i8::from(yes);
                c.prompt.push(p as u32);
                c.labels.push(labels);
            }
        }
        c
    }

    #[test]
    fn a_calibration_writes_a_file_the_engine_reads_back() {
        let c = captured(80, false);
        let (set, report) = train_on(&c, "M", 59, "abc", "Bf16", None).unwrap();
        let set = set.unwrap();
        assert_eq!((set.layer, set.hidden, set.x_base), (59, 12, X_BASE));
        assert_eq!(set.probes.iter().map(|p| p.name.as_str()).collect::<Vec<_>>(), ["code"]);
        assert_eq!((report.prompts, report.rows), (80, 3200));
        assert!(report.probes.iter().any(|(n, o, _)| n == "uncertain" && o.starts_with("skipped")));
        let text = file_json(&set, &report);
        let back = ProbeSet::parse(&text).unwrap();
        assert_eq!(back.probes[0].weights, set.probes[0].weights);
        assert!((back.probes[0].unit - set.probes[0].unit).abs() <= set.probes[0].unit * 1e-6);
        let v = parse_json(&text).unwrap();
        assert_eq!(v.get("calibration").and_then(|c| c.get("fingerprint")).and_then(JsonValue::as_str), Some("abc"));
        // the same probes on rows of a model they do not fit score at chance or below, and say so
        let other = captured(80, true);
        let (_, again) = train_on(&other, "M", 59, "def", "Fp8", Some(&set)).unwrap();
        let (name, score) = &again.previous[0];
        assert_eq!(name, "code");
        assert!(score.as_ref().is_some_and(|s| s.accuracy < 0.1), "{score:?}");
        // and on rows they fit, as well as when they were made
        let (_, same) = train_on(&c, "M", 59, "abc", "Bf16", Some(&set)).unwrap();
        assert!(same.previous[0].1.as_ref().is_some_and(|s| s.accuracy > 0.99));
        // probes of another layer or width are not compared
        let (_, none) = train_on(&c, "M", 58, "abc", "Bf16", Some(&set)).unwrap();
        assert!(none.previous.is_empty());
    }

    // One model directory served at two precisions keeps both files: the newer calibration
    // takes the cache path, the older one rests under its fingerprint and is still found.
    #[test]
    fn probes_of_another_fingerprint_are_kept_beside_the_new_ones() {
        let dir = std::env::temp_dir().join(format!("gaudium-probes-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cache = dir.join(FILE_NAME);
        let c = captured(80, false);
        let (bf16, fp8) = ("b".repeat(64), "f".repeat(64));
        let write = |key: &str, precision: &str| {
            let (set, report) = train_on(&c, "M", 59, key, precision, None).unwrap();
            set_aside(&cache).unwrap();
            write_private(&cache, &file_json(&set.unwrap(), &report)).unwrap();
        };
        assert_eq!(fresh(&cache, &bf16), None);
        write(&bf16, "Bf16");
        assert_eq!(fresh(&cache, &bf16), Some(cache.clone()));
        assert_eq!(fresh(&cache, &fp8), None);
        write(&fp8, "Fp8");
        assert_eq!(fresh(&cache, &fp8), Some(cache.clone()));
        let rest = keyed_path(&cache, &bf16);
        assert_eq!(rest, dir.join("probes.bbbbbbbbbbbb.json"));
        assert_eq!(fresh(&cache, &bf16), Some(rest));
        // a file made by hand (no fingerprint) is never chosen, and is kept when it is replaced
        let by_hand = std::fs::read_to_string(&cache).unwrap().replace(&format!("\"fingerprint\":\"{fp8}\","), "");
        std::fs::write(&cache, by_hand).unwrap();
        assert!(read(&cache).is_ok_and(|(_, made_for)| made_for.is_none()));
        assert_eq!(fresh(&cache, &fp8), None);
        set_aside(&cache).unwrap();
        assert!(!cache.exists() && dir.join("probes.previous.json").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // One process that loads a model directory at a second precision reads the second file:
    // the set it read from the same path before is not kept for it.
    #[test]
    fn a_replaced_probes_file_is_read_again() {
        let dir = std::env::temp_dir().join(format!("gaudium-probes-reread-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let cache = dir.join(FILE_NAME);
        let (bf16, fp8) = ("b".repeat(64), "f".repeat(64));
        let write = |rows: &Captured, unit: u64, key: &str| {
            let (set, report) = train_on(rows, "M", unit, key, "any", None).unwrap();
            set_aside(&cache).unwrap();
            write_private(&cache, &file_json(&set.unwrap(), &report)).unwrap();
        };
        write(&captured(80, false), 59, &bf16);
        let first = probes::load(&cache).unwrap();
        assert_eq!(first.layer, 59);
        write(&captured(80, true), 58, &fp8);
        let second = probes::load(&cache).unwrap();
        assert_eq!(second.layer, 58, "the set of the replaced file was served again");
        assert_ne!(second.probes[0].weights, first.probes[0].weights);
        // the older file is read from where it rests, not from what the cache path held
        assert_eq!(probes::load(&keyed_path(&cache, &bf16)).unwrap().layer, 59);
        // a file written over one that was read at the same path is read again too
        write_private(&cache, &std::fs::read_to_string(keyed_path(&cache, &bf16)).unwrap()).unwrap();
        assert_eq!(probes::load(&cache).unwrap().layer, 59);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn too_few_prompts_are_no_calibration() {
        let c = captured(MIN_ROUNDS * ROUND - 1, false);
        assert!(train_on(&c, "M", 59, "abc", "Bf16", None).unwrap_err().contains("only 39"));
    }

    #[test]
    fn the_probes_file_is_beside_the_model() {
        assert_eq!(cache_path(Path::new("/models/M/")), PathBuf::from("/models/M-gaudium-pc/probes.json"));
    }
}

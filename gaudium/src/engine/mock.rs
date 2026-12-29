//! A card-free stand-in engine for testing the server and the Web UI (`gaudium --serve
//! --mock-engine`).
//!
//! It never opens the card, compiles nothing and writes no card-lock or live record. Each served
//! model reads only its `config.json`, its tokenizer and (when the model has a vision tower) its
//! image processor settings, so the server around it is the real one: chat templates, reasoning
//! and tool parsing, streaming, the readout, the engine lifecycle (load, park, model switch).
//!
//! A request gets a fixed reply: a reasoning block when the prompt opens one, then a short
//! Markdown answer (a heading, a list, a code block) that names the prompt's size and its images.
//! Its tokens come from the model's own tokenizer, at `--mock-speed <tok/s>`; the prefill takes
//! 20 ms plus the prompt at 4000 tokens a second. Sampling settings are accepted and not applied:
//! every request of the same prompt gets the same reply. A cancel is seen between tokens, as an
//! engine sees it between launches.
//!
//! Steering and log-probabilities work on numbers made from the prompt's token IDs ([`numbers`]): the
//! same prompt always gives the same rows, a dose changes the logits, and mode auto takes its verdict
//! with the arithmetic of the Direct engines. The reply stays the fixed one.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::{EmbedOpts, EmbedReport, EngineConfig, GenEngine, GenParams, GenReport};
use crate::model_spec::{ModelSpec, PoolingType};
use crate::tokenizer::Tokenizer;

/// Default replay speed of `--mock-engine` (`--mock-speed`), tokens per second.
pub const DEFAULT_TOK_S: f64 = 60.0;

/// The prefill's simulated time: a fixed part and a rate.
const PREFILL_FIXED_MS: f64 = 20.0;
const PREFILL_TOK_S: f64 = 4000.0;

/// `--mock-speed <tok/s>`: a speed from 1 to 100000 tokens a second.
pub fn parse_speed(text: &str) -> Result<f64, String> {
    match text.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && (1.0..=100_000.0).contains(&v) => Ok(v),
        _ => Err(format!(
            "--mock-speed: '{text}' is not a speed from 1 to 100000 tokens a second"
        )),
    }
}

/// The card-free stand-in engine of one served model.
pub struct MockEngine {
    spec: ModelSpec,
    tok: Tokenizer,
    max_ctx: u64,
    tok_s: f64,
    is_embedding: bool,
    default_pooling: PoolingType,
    vision: Option<crate::vision::VisionSpec>,
    steer: Option<std::sync::Arc<crate::steer::Steering>>,
    pending_images: usize,
    last_images: usize,
    requests: u64,
    /// The fake device, held open while this engine is loaded (`GAUDIUM_MOCK_DEVICE`).
    _device: Option<std::fs::File>,
}

/// `GAUDIUM_MOCK_DEVICE=<file>[,<seconds>]`: a fake device for card-sharing tests. The engine
/// holds the file open from its load to its release, as a real engine holds the device, and its
/// load takes that many seconds more.
fn open_fake_device() -> Result<Option<std::fs::File>, String> {
    let Some(v) = std::env::var("GAUDIUM_MOCK_DEVICE")
        .ok()
        .filter(|v| !v.is_empty())
    else {
        return Ok(None);
    };
    let (path, secs) = v.rsplit_once(',').unwrap_or((v.as_str(), "0"));
    let secs: f64 = secs
        .parse()
        .ok()
        .filter(|s: &f64| (0.0..=600.0).contains(s))
        .ok_or_else(|| format!("GAUDIUM_MOCK_DEVICE: '{v}' (expected <file>[,<seconds>])"))?;
    let f = std::fs::File::open(path).map_err(|e| format!("GAUDIUM_MOCK_DEVICE {path}: {e}"))?;
    std::thread::sleep(Duration::from_secs_f64(secs));
    Ok(Some(f))
}

impl MockEngine {
    /// "Loads" the model of `cfg`: its description, tokenizer and image settings.
    pub fn load(cfg: &EngineConfig, tok_s: f64) -> Result<Self, String> {
        let dir = &cfg.model_dir;
        let mt = crate::model_text::ModelText::open(dir).map_err(|e| {
            format!(
                "--mock-engine needs a checkpoint directory or GGUF ({}): {e}",
                dir.display()
            )
        })?;
        let spec = mt.spec()?;
        let tok = mt.tokenizer_for(&spec)?;
        let is_embedding = spec.is_embedding || cfg.embed_mode;
        if !is_embedding && cfg.embed_pooling.is_some() {
            return Err("--pooling requires an embedding model (or --embeddings)".into());
        }
        let default_pooling = cfg.embed_pooling.unwrap_or(spec.pooling);
        let vision = (cfg.vision_max_patches > 0 && dir.is_dir())
            .then(|| crate::vision::VisionSpec::from_model_dir(dir).ok())
            .flatten();
        let steer = cfg.steer_file.as_ref().map(crate::steer::load).transpose()?;
        if let Some(st) = steer.as_ref().filter(|st| st.patch.hidden != spec.hidden) {
            return Err(format!("{}: the patch is for hidden={}, the model has {}", crate::nic::options::STEER_FLAG, st.patch.hidden, spec.hidden));
        }
        Ok(Self {
            spec,
            tok,
            max_ctx: cfg.max_ctx,
            tok_s,
            is_embedding,
            default_pooling,
            vision,
            steer,
            pending_images: 0,
            last_images: 0,
            requests: 0,
            _device: open_fake_device()?,
        })
    }

    /// The reply text for `prompt` (the decoded prompt, `prompt_tokens` tokens, `images`
    /// images): a reasoning block first when the prompt opened one; then, for a prompt in the
    /// Qwen tool form (`<tools>` in it), a call of the first tool offered unless the last user
    /// turn carries a tool result, which the answer quotes instead.
    pub fn reply_text(prompt: &str, prompt_tokens: usize, images: usize) -> String {
        let reasoning = if opens_reasoning(prompt) {
            "The mock engine does not reason; this block shows where reasoning goes.\n</think>\n\n"
        } else {
            ""
        };
        let last_user = prompt
            .rfind("<|im_start|>user")
            .map_or("", |i| &prompt[i..]);
        if let Some(result) = tool_result(last_user) {
            let quoted: String = result.chars().take(200).collect();
            return format!(
                "{reasoning}The tool answered (mock engine, no model ran):\n\n> {}",
                quoted.replace('\n', " ")
            );
        }
        if let Some(name) = first_tool(prompt) {
            return format!(
                "{reasoning}I will call {name} (mock engine, no model ran).\n\n\
                 <tool_call>\n<function={name}>\n</function>\n</tool_call>"
            );
        }
        let pictures = match images {
            0 => String::new(),
            1 => " and one image".to_string(),
            n => format!(" and {n} images"),
        };
        format!(
            "{reasoning}## Mock reply\n\n\
             This server runs the card-free mock engine (`--mock-engine`): no model ran.\n\n\
             - prompt: {prompt_tokens} tokens{pictures}\n\
             - reply: fixed text, streamed at the mock's speed\n\n\
             ```text\nGaudium mock engine\n```\n\n\
             Every request with this prompt gets this reply."
        )
    }

    /// The dose of a request, with the verdict of mode auto taken on a row of [`numbers`].
    fn dose(&self, prompt: &[i32], params: &GenParams) -> Result<f32, String> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(st) = &self.steer {
            use super::direct_steer::{eval_prompt_verdict, resolve_start, SteerStart};
            return match resolve_start(st, params.steer.as_ref(), prompt)?.start {
                SteerStart::Fixed(dose) => Ok(dose),
                SteerStart::Auto { reading, verdict_row } => {
                    let end = (verdict_row + 1).min(prompt.len());
                    let row = numbers::hidden(&prompt[..end], st.patch.hidden as usize);
                    let bytes: Vec<u8> = row.iter().flat_map(|&v| crate::fp8::f32_to_bf16_rne(v).to_le_bytes()).collect();
                    let verdict = eval_prompt_verdict(&st.patch, reading, &bytes)?;
                    super::direct_steer::record_prompt_verdict(
                        st,
                        params.steer.as_ref(),
                        params.insight.as_ref(),
                        verdict,
                    );
                    Ok(verdict.dose)
                }
            };
        }
        let _ = (prompt, params);
        Ok(0.0)
    }

    fn sleep_or_cancel(d: Duration, cancel: Option<&AtomicBool>) -> bool {
        let end = Instant::now() + d;
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                return true;
            }
            let now = Instant::now();
            if now >= end {
                return false;
            }
            std::thread::sleep((end - now).min(Duration::from_millis(10)));
        }
    }
}

/// Rows made from token IDs alone.
mod numbers {
    fn hash(a: u64, b: u64) -> u64 {
        let x = (a ^ b.rotate_left(32)).wrapping_add(0x9e37_79b9_7f4a_7c15);
        let x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^ (x >> 31)
    }

    /// `h` in `[0, 1)`.
    fn unit(h: u64) -> f32 {
        (h >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A hidden row: the mean of one fixed vector for each token, so prompts that share words are near
    /// each other.
    pub fn hidden(ids: &[i32], width: usize) -> Vec<f32> {
        let mut row = vec![0.0f32; width];
        for &id in ids {
            for (d, v) in row.iter_mut().enumerate() {
                *v += 8.0 * (unit(hash(id as u64, d as u64)) - 0.5);
            }
        }
        row.iter().map(|v| v / ids.len().max(1) as f32).collect()
    }

    /// The logits before reply token `at`, which is `best`: the dose moves every other token's.
    pub fn logits(ids: &[i32], at: usize, best: i32, dose: f32, vocab: usize) -> Vec<f32> {
        let seed = ids.iter().fold(at as u64, |h, &id| hash(h, id as u64));
        let of = |t: usize| 4.0 * unit(hash(seed, t as u64)) + dose * unit(hash(!seed, t as u64));
        (0..vocab).map(|t| if t as i32 == best { 12.0 } else { of(t) }).collect()
    }
}

/// The name of the first tool a prompt in the Qwen tool form offers.
fn first_tool(prompt: &str) -> Option<&str> {
    let tools = &prompt[prompt.find("<tools>")?..];
    let after = &tools[tools.find("\"name\": \"")? + 9..];
    let name = &after[..after.find('"')?];
    (!name.is_empty()).then_some(name)
}

/// The content of the first tool result in a user turn (`<tool_response>..</tool_response>`).
fn tool_result(turn: &str) -> Option<&str> {
    let start = turn.find("<tool_response>")? + "<tool_response>".len();
    let rest = &turn[start..];
    Some(rest[..rest.find("</tool_response>").unwrap_or(rest.len())].trim())
}

/// Whether a prompt ends inside an opened reasoning block (`<think>` with no `</think>` after it).
fn opens_reasoning(tail: &str) -> bool {
    match (tail.rfind("<think>"), tail.rfind("</think>")) {
        (Some(open), Some(close)) => open > close,
        (Some(_), None) => true,
        _ => false,
    }
}

impl GenEngine for MockEngine {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn max_ctx(&self) -> u64 {
        self.max_ctx
    }

    fn hbm_bytes(&self) -> [u64; 5] {
        [0; 5]
    }

    fn is_embedding(&self) -> bool {
        self.is_embedding
    }

    fn embed_batch(
        &mut self,
        inputs: &[Vec<i32>],
        opts: &EmbedOpts,
        cancel: Option<&AtomicBool>,
    ) -> Result<EmbedReport, String> {
        if !self.is_embedding {
            return Err("model does not support embeddings".into());
        }
        if inputs.is_empty() {
            return Ok(EmbedReport::default());
        }
        let hid = self.spec.hidden as usize;
        let dim = match opts.dimensions {
            Some(d) => {
                if d == 0 || d > hid {
                    return Err(format!("dimensions={d} out of supported range 1..={hid}"));
                }
                d
            }
            None => hid,
        };
        let pooling = opts.pooling.unwrap_or(self.default_pooling);
        let t0 = Instant::now();
        let total_toks: usize = inputs.iter().map(Vec::len).sum();
        for seq in inputs {
            if seq.is_empty() {
                return Err("embedding input must contain at least 1 token".into());
            }
            if seq.len() as u64 > self.max_ctx {
                return Err(format!(
                    "request ({} tokens) exceeds the available context size ({} tokens), try increasing it",
                    seq.len(),
                    self.max_ctx
                ));
            }
        }
        let prefill = Duration::from_secs_f64((1.0 + total_toks as f64 / PREFILL_TOK_S) / 1e3);
        if Self::sleep_or_cancel(prefill, cancel) {
            return Err("embedding request cancelled".into());
        }

        let splitmix = |mut x: u64| -> f64 {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            x ^= x >> 31;
            ((x >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        };
        let pool_tag = match pooling {
            PoolingType::Last => 0x11u64,
            PoolingType::Mean => 0x22u64,
            PoolingType::Cls => 0x33u64,
        };
        let mut embeddings = Vec::with_capacity(inputs.len());
        for seq in inputs {
            let mut vec_f64 = vec![0.0f64; hid];
            let anchor = match pooling {
                PoolingType::Last => *seq.last().unwrap() as u64,
                PoolingType::Cls => seq[0] as u64,
                PoolingType::Mean => 0,
            };
            let mut h = (seq.len() as u64)
                .wrapping_mul(0x517c_c1b7_2722_0a95)
                ^ pool_tag
                ^ anchor.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            for (pos, &tok) in seq.iter().enumerate() {
                h = h.rotate_left(7) ^ ((tok as u64).wrapping_add((pos as u64) * 131));
            }
            for (d, slot) in vec_f64.iter_mut().take(dim).enumerate() {
                *slot = splitmix(h ^ ((d as u64).wrapping_mul(0x2545_f491_4f6c_dd1d)));
            }
            let truncated = &vec_f64[..dim];
            let scale = if opts.normalize {
                let norm = truncated.iter().map(|v| v * v).sum::<f64>().sqrt();
                if norm > 0.0 { 1.0 / norm } else { 1.0 }
            } else {
                1.0
            };
            embeddings.push(truncated.iter().map(|v| (v * scale) as f32).collect());
        }
        self.requests += inputs.len() as u64;
        Ok(EmbedReport {
            embeddings,
            prompt_tokens: total_toks,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
            batches: 1,
        })
    }

    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        self.vision.as_ref()
    }

    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        if self.vision.is_none() {
            return Err("this engine has no image input".into());
        }
        self.pending_images = images.len();
        Ok(())
    }

    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        self.requests += 1;
        let images = std::mem::take(&mut self.pending_images);
        self.last_images = images;
        let mut rep = GenReport {
            prompt_tokens: prompt_ids.len(),
            method: "mock".into(),
            ..GenReport::default()
        };
        let t0 = Instant::now();
        let prefill =
            Duration::from_secs_f64((PREFILL_FIXED_MS + 1e3 * prompt_ids.len() as f64 / PREFILL_TOK_S) / 1e3);
        if Self::sleep_or_cancel(prefill, cancel) {
            rep.stopped_by_cancel = true;
            return Ok(rep);
        }
        let dose = self.dose(prompt_ids, params)?;
        rep.ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
        rep.prefill_tok_s = prompt_ids.len() as f64 / (rep.ttft_ms / 1e3).max(1e-9);
        let prompt = self.tok.decode(prompt_ids, false);
        let ids = self
            .tok
            .encode(&Self::reply_text(&prompt, prompt_ids.len(), images), true);
        let per_token = Duration::from_secs_f64(1.0 / self.tok_s);
        let t1 = Instant::now();
        for id in ids {
            if rep.generated_tokens.len() as u64 >= params.max_new {
                break;
            }
            if !rep.generated_tokens.is_empty() && Self::sleep_or_cancel(per_token, cancel) {
                rep.stopped_by_cancel = true;
                break;
            }
            if let Some(tap) = &params.logprobs {
                let row = numbers::logits(prompt_ids, rep.generated_tokens.len(), id, dose, self.spec.vocab as usize);
                let dev = super::shared::sampling::dev_params(params, self.spec.vocab);
                tap.push(tap.read_row_f32(&row, &dev, id));
            }
            rep.generated_tokens.push(id);
            on_token(id);
        }
        if !rep.stopped_by_cancel && (rep.generated_tokens.len() as u64) < params.max_new {
            rep.stopped_by_eos = true;
        }
        let n = rep.generated_tokens.len();
        rep.decode_ms = t1.elapsed().as_secs_f64() * 1e3;
        rep.launches = n.saturating_sub(1) as u64;
        rep.tokens_per_launch = 1.0;
        if n > 1 {
            rep.ms_per_step = rep.decode_ms / (n - 1) as f64;
            rep.decode_tok_s = (n - 1) as f64 / (rep.decode_ms / 1e3).max(1e-9);
        }
        Ok(rep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_speed_is_a_positive_rate() {
        assert_eq!(parse_speed("60").unwrap(), 60.0);
        assert_eq!(parse_speed(" 2.5 ").unwrap(), 2.5);
        assert!(parse_speed("0").is_err());
        assert!(parse_speed("-1").is_err());
        assert!(parse_speed("fast").is_err());
        assert!(parse_speed("1e9").is_err());
    }

    #[test]
    fn reasoning_comes_first_only_when_the_prompt_opened_it() {
        let open = MockEngine::reply_text("<|im_start|>assistant\n<think>\n", 12, 0);
        assert!(open.starts_with("The mock engine does not reason"));
        assert!(open.contains("</think>\n\n## Mock reply"));
        let closed = MockEngine::reply_text("assistant\n<think>\n\n</think>\n\n", 12, 0);
        assert!(closed.starts_with("## Mock reply"));
        let plain = MockEngine::reply_text("<start_of_turn>model\n", 12, 0);
        assert!(plain.starts_with("## Mock reply"));
    }

    #[test]
    fn a_prompt_with_tools_gets_a_call_then_an_answer_from_the_result() {
        let offer = "<|im_start|>system\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\"}}\n</tools><|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n<|im_start|>assistant\n<think>\n";
        let call = MockEngine::reply_text(offer, 30, 0);
        assert!(call.contains("</think>"));
        assert!(call.ends_with("<tool_call>\n<function=get_weather>\n</function>\n</tool_call>"));
        let back = format!("{offer}\n</think>\n\n<tool_call>..</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nsunny, 21 C\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n");
        let answer = MockEngine::reply_text(&back, 60, 0);
        assert!(answer.contains("> sunny, 21 C"), "{answer}");
        assert!(!answer.contains("<tool_call>"));
    }

    #[test]
    fn the_reply_names_the_prompt_and_its_images() {
        assert!(MockEngine::reply_text("", 7, 0).contains("prompt: 7 tokens\n"));
        assert!(MockEngine::reply_text("", 7, 1).contains("prompt: 7 tokens and one image"));
        assert!(MockEngine::reply_text("", 7, 3).contains("and 3 images"));
    }
}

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
//! Its tokens come from the model's own tokenizer, at `--mock-engine <tok/s>`; the prefill takes
//! 20 ms plus the prompt at 4000 tokens a second. Sampling settings are accepted and not applied:
//! every request of the same prompt gets the same reply. A cancel is seen between tokens, as an
//! engine sees it between launches.

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use super::{EngineConfig, GenEngine, GenParams, GenReport};
use crate::model_spec::ModelSpec;
use crate::tokenizer::Tokenizer;

/// Default replay speed of `--mock-engine`, tokens per second.
pub const DEFAULT_TOK_S: f64 = 60.0;

/// The prefill's simulated time: a fixed part and a rate.
const PREFILL_FIXED_MS: f64 = 20.0;
const PREFILL_TOK_S: f64 = 4000.0;

/// `--mock-engine [tok/s]`: a speed from 1 to 100000 tokens a second.
pub fn parse_speed(text: &str) -> Result<f64, String> {
    match text.trim().parse::<f64>() {
        Ok(v) if v.is_finite() && (1.0..=100_000.0).contains(&v) => Ok(v),
        _ => Err(format!(
            "--mock-engine: '{text}' is not a speed from 1 to 100000 tokens a second"
        )),
    }
}

/// The card-free stand-in engine of one served model.
pub struct MockEngine {
    spec: ModelSpec,
    tok: Tokenizer,
    max_ctx: u64,
    tok_s: f64,
    vision: Option<crate::vision::VisionSpec>,
    pending_images: usize,
    last_images: usize,
    requests: u64,
}

impl MockEngine {
    /// "Loads" the model of `cfg`: its description, tokenizer and image settings.
    pub fn load(cfg: &EngineConfig, tok_s: f64) -> Result<Self, String> {
        let dir = &cfg.model_dir;
        if !dir.is_dir() {
            return Err(format!(
                "--mock-engine needs a checkpoint directory (config.json, tokenizer.json): {}",
                dir.display()
            ));
        }
        let spec = ModelSpec::from_config_file(dir.join("config.json"))
            .map_err(|e| format!("load config.json: {e}"))?;
        let tok = Tokenizer::from_model_dir(dir).map_err(|e| format!("load tokenizer: {e}"))?;
        let vision = (cfg.vision_max_patches > 0)
            .then(|| crate::vision::VisionSpec::from_model_dir(dir).ok())
            .flatten();
        Ok(Self {
            spec,
            tok,
            max_ctx: cfg.max_ctx,
            tok_s,
            vision,
            pending_images: 0,
            last_images: 0,
            requests: 0,
        })
    }

    /// The reply text for a prompt of `prompt_tokens` tokens with `images` images, after the
    /// prompt `tail` (its last characters): a reasoning block first when the prompt opened one.
    pub fn reply_text(tail: &str, prompt_tokens: usize, images: usize) -> String {
        let reasoning = if opens_reasoning(tail) {
            "The mock engine does not reason; this block shows where reasoning goes.\n</think>\n\n"
        } else {
            ""
        };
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
        rep.ttft_ms = t0.elapsed().as_secs_f64() * 1e3;
        rep.prefill_tok_s = prompt_ids.len() as f64 / (rep.ttft_ms / 1e3).max(1e-9);
        let tail_ids = &prompt_ids[prompt_ids.len().saturating_sub(16)..];
        let tail = self.tok.decode(tail_ids, false);
        let ids = self
            .tok
            .encode(&Self::reply_text(&tail, prompt_ids.len(), images), true);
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
    fn the_reply_names_the_prompt_and_its_images() {
        assert!(MockEngine::reply_text("", 7, 0).contains("prompt: 7 tokens\n"));
        assert!(MockEngine::reply_text("", 7, 1).contains("prompt: 7 tokens and one image"));
        assert!(MockEngine::reply_text("", 7, 3).contains("and 3 images"));
    }
}

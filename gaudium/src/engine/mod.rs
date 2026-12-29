//! Model weight packers and Intel Gaudi 2 execution engines.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use crate::model_spec::{ModelFamily, ModelSpec};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_list;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_dense;
mod direct_graph;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_wait;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_wire;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_feed;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_image;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_prompt;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_audio;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_batch_pick;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_lane_drafts;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_handover;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_lanes;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod lane_media;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod lane_reuse;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_abi;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_windows;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_batch_worker;
pub(crate) mod direct_worker;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_calibrate;
/// The kernels of a block drafter at the shapes of its own graph.
mod direct_dflash2;
pub(crate) mod draft_scales;
pub mod draft_shortlist;
mod direct_experts;
mod direct_gdn;
mod graph_shared;
mod host_pick;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod direct_load;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_order;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_schedule;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_close;
#[doc(hidden)]
pub mod direct_left;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_restarts;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_owner;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_refusal;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_pages;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_host;
pub mod host_table;
mod direct_files;
mod restore_or_read;
mod direct_prefix;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_state;
pub(crate) use direct_prefix::{note, quietly};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_vit;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_f32_rows;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_row_list;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod listed_pick;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_sampling;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_select;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod draft_rows;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_steer;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_spare;
pub(crate) mod direct_beside;
pub(crate) mod direct_hbm;
pub(crate) mod direct_plans;
pub(crate) mod direct_trace;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) mod direct_fp8;
pub mod embed;
mod file_awake;
pub mod first_scales;
pub mod fp8_graph;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod fp8_onescale;
pub mod fp8_pack;
pub mod gemma4;
pub mod gemma4_fp8;
pub mod gemma4_packer;
pub mod inkling2;
pub mod insight;
pub mod lbf16;
pub mod load_formats;
pub mod lm_head;
pub(crate) mod lane_slices;
pub(crate) mod prefill_shapes;
pub(crate) mod prof_rt;
pub mod mem_report;
pub mod mme_moe;
pub mod mock;
pub mod moe;
pub mod moe_autoround;
pub mod moe_pack;
pub mod moe_slots;
pub mod multi_card;
pub mod muse_glimmer;
pub mod nemochonk;
pub mod packer;
pub mod qwen3;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod qwen_image;
pub mod qwen3_traffic;
pub mod qwen4;
pub mod qwen4_ple;
mod qwen4_ple_cache;
pub(crate) mod qwen4_ple_ram;
pub use shared::ple_tier as qwen4_ple_tier;
pub mod rope;
pub mod sampler;
pub mod shared;
pub mod step_opts;
pub mod w4;
pub(crate) mod teacher_force;
pub mod option_support;

mod recipe_prepare;
#[doc(hidden)]
pub use recipe_prepare::{DecodeRecipe, PreparedDecodeRecipe};

/// Engine-independent load configuration (model dir, kernels, context capacity, recipe cache).
pub type EngineConfig = shared::config::Qwen3Config;
/// Engine-independent generation parameters (sampling, limits, EOS handling).
pub type GenParams = shared::gen_params::Qwen3GenParams;
/// Engine-independent generation report (prefill and decode timings kept separate).
pub type GenReport = shared::gen_report::Qwen3GenReport;

/// Options controlling embedding execution (`pooling`, optional MRL truncation `dimensions`, L2 `normalize`).
#[derive(Debug, Clone)]
pub struct EmbedOpts {
    pub pooling: Option<crate::model_spec::PoolingType>,
    pub dimensions: Option<usize>,
    pub normalize: bool,
}

impl Default for EmbedOpts {
    fn default() -> Self {
        Self {
            pooling: None,
            dimensions: None,
            normalize: true,
        }
    }
}

/// Output vectors and timing/usage counters from a batched embedding execution.
#[derive(Debug, Clone, Default)]
pub struct EmbedReport {
    pub embeddings: Vec<Vec<f32>>,
    pub prompt_tokens: usize,
    pub elapsed_ms: f64,
    pub batches: usize,
}

/// One request handed to an engine's lanes (`GenEngine::serve_lanes`).
pub struct LaneJob {
    /// Caller's id of the request (shown per lane in `/slots`).
    pub id: u64,
    pub prompt: Vec<i32>,
    pub params: GenParams,
    /// Tower inputs of a request with images, in prompt order (such a request runs alone unless the
    /// engine's [lanes keep their media](GenEngine::lanes_keep_media)).
    pub images: Option<Vec<crate::vision::PreparedImage>>,
    /// Decoded audio clips of a request with audio, in prompt order (the same goes for it).
    pub audio: Option<Vec<crate::audio::ClipFeatures>>,
    /// Set by the caller to stop the request; checked between synced launches.
    pub cancel: Arc<AtomicBool>,
    /// Receives this request's events, on the engine's thread: it must not block.
    pub out: Box<dyn FnMut(LaneOut) + Send>,
}

impl LaneJob {
    /// Whether this request carries images.
    pub fn has_images(&self) -> bool {
        self.images.as_ref().is_some_and(|v| !v.is_empty())
    }

    /// Whether this request carries decoded audio clips.
    pub fn has_audio(&self) -> bool {
        self.audio.as_ref().is_some_and(|v| !v.is_empty())
    }

    /// Whether this request must run alone across lanes (`g4l_job_exclusive` composed with
    /// `ln_vision_exclusive`), given whether the loaded engine shares its decode RoPE tables
    /// across lanes.
    pub fn exclusive(&self, shares_decode_rope: bool) -> bool {
        crate::verified::g4l_job_exclusive(
            crate::verified::ln_vision_exclusive(self.has_images(), shares_decode_rope),
            self.has_audio(),
        )
    }
}

/// What an engine tells one lane request.
pub enum LaneOut {
    /// The request entered lane `lane`: its prefill starts now. `steps`: the engine reports the
    /// request's decode launches (`Step`); without them a reader can not tell launches apart.
    Started { lane: usize, steps: bool },
    /// Prompt tokens the lane took over from a held prefix (not prefilled), reported once the
    /// prefix plan is known and before the first token.
    PromptCached(u64),
    /// The lane read on: `rows` tokens of the prompt are in its context, `cached` of them from a
    /// held prefix.
    PromptRead { rows: u64, cached: u64 },
    /// The step the lane takes now verifies these drafts. Only a request that asked to see them
    /// (`GenParams::ghost`) is told, behind the tokens and the `Step` of the launch before.
    Drafts(crate::ghost::GhostDraft),
    /// A generated token, in order.
    Token(i32),
    /// One decode launch of the request (the lane's own share of a batched step): the decode
    /// tokens it committed (the request's first token is no decode launch's), and the drafts it
    /// verified and kept. Its tokens come as `Token`s, before or after this event.
    Step {
        emitted: u64,
        drafted: u64,
        accepted: u64,
    },
    /// The request is over (the last event it gets).
    Done(Box<LaneDone>),
}

impl LaneOut {
    /// Returns the emitted token ID when this event carries a generated token.
    pub fn as_token(&self) -> Option<i32> {
        match self {
            Self::Token(t) => Some(*t),
            _ => None,
        }
    }
}

/// The end of a lane request: its report, and what the engine knew about it then.
pub struct LaneDone {
    pub report: Result<GenReport, String>,
    /// The tower's timings of a request with images.
    pub vision: Option<crate::vision::VisionReport>,
    /// Prefix reuse of the lane the request ran in, as of its end.
    pub prefix: Option<shared::prefix_cache::PrefixStats>,
    /// The engine's host-RAM tier as of the request's end.
    pub host_tier: Option<shared::tier_report::TierFacts>,
}

/// A lane request's decode launches as [`LaneOut::Step`] events. A lane engine keeps one per
/// request and calls [`LaneSteps::report`] once a launch's tokens are handed over (and before the
/// request's `Done`). Each call reports what was added since the last one, so a call with
/// nothing new sends nothing and every launch is reported once.
#[derive(Debug, Default, Clone, Copy)]
pub struct LaneSteps {
    decode: u64,
    drafted: u64,
    accepted: u64,
}

impl LaneSteps {
    /// The request's totals so far: `generated` tokens (the first one included) and the drafts
    /// verified / kept. A launch that committed no decode token is no step of the reply: its
    /// drafts go with the next one.
    pub fn report(
        &mut self,
        generated: u64,
        drafted: u64,
        accepted: u64,
        out: &mut (impl FnMut(LaneOut) + ?Sized),
    ) {
        let decode = generated.saturating_sub(1);
        if decode <= self.decode {
            return;
        }
        out(LaneOut::Step {
            emitted: decode - self.decode,
            drafted: drafted.saturating_sub(self.drafted),
            accepted: accepted.saturating_sub(self.accepted),
        });
        *self = Self {
            decode,
            drafted,
            accepted,
        };
    }
}

/// Whether a lane request run on the engine's single-request path gets `Step` events: the engine
/// has a launch feed ([`generate_in_lane`]).
pub fn lane_feed_steps(eng: &(impl GenEngine + ?Sized)) -> bool {
    eng.live_profile().is_some_and(|h| h.is_live())
}

/// Runs the prompt `ids` for its rows alone, which a later request may go on from
/// ([`GenEngine::read_ahead`]): nobody gets its one token.
pub(crate) fn read_rows_ahead<E: GenEngine + ?Sized>(eng: &mut E, ids: &[i32], steer: Option<crate::steer::Request>, cancel: &AtomicBool) -> Result<GenReport, String> {
    let params = GenParams { max_new: 1, read_ahead: true, steer, ..GenParams::default() };
    eng.generate_cancellable(ids, &params, Some(cancel), &mut |_| {})
}

/// Runs one lane request on the engine's single-request path (`gen`, which calls
/// `generate_cancellable` with the token callback it is given): its tokens go to `out` as
/// `Token`s and, when the engine has a launch feed, its decode launches as `Step`s (the feed's
/// `step` calls, in the order the engine makes them).
pub fn generate_in_lane<E: GenEngine + ?Sized>(
    eng: &mut E,
    out: &mut Box<dyn FnMut(LaneOut) + Send>,
    gen: impl FnOnce(&mut E, &mut dyn FnMut(i32)) -> Result<GenReport, String>,
) -> Result<GenReport, String> {
    use std::sync::Mutex;
    let feed = eng.live_profile().filter(|h| h.is_live());
    // the launch sink runs on the engine's thread, as the token callback does: both write to `out`
    let shared = Arc::new(Mutex::new(std::mem::replace(out, Box::new(|_| {}))));
    if let Some(h) = &feed {
        let o = Arc::clone(&shared);
        let mut cached_sent = 0u64;
        h.set_launch_sink(Some(Box::new(move |ev| {
            let mut out = o.lock().unwrap_or_else(|e| e.into_inner());
            if ev.prompt_cached > cached_sent {
                cached_sent = ev.prompt_cached;
                out(LaneOut::PromptCached(cached_sent));
            }
            if ev.kind == crate::live_report::LaunchKind::Prefill && ev.prefill_pos > 0 {
                out(LaneOut::PromptRead { rows: ev.prefill_pos, cached: ev.prompt_cached });
            }
            if ev.kind == crate::live_report::LaunchKind::Step {
                out(LaneOut::Step {
                    emitted: ev.launch_emitted,
                    drafted: ev.launch_drafted,
                    accepted: ev.launch_accepted,
                });
            }
        })));
    }
    let report = gen(eng, &mut |t| {
        (shared.lock().unwrap_or_else(|e| e.into_inner()))(LaneOut::Token(t))
    });
    if let Some(h) = &feed {
        h.set_launch_sink(None);
    }
    *out = match Arc::try_unwrap(shared) {
        Ok(m) => m.into_inner().unwrap_or_else(|e| e.into_inner()),
        // (the sink was cleared: nothing else holds it)
        Err(_) => Box::new(|_| {}),
    };
    report
}

/// What `LaneFeed::head` sees.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeedHead {
    /// The oldest waiting request; `exclusive`: it must run alone.
    Job { exclusive: bool },
    /// Nothing waits (the engine goes on with its busy lanes).
    Empty,
    /// Nothing waits and no lane is busy: the session is over, `serve_lanes` returns.
    End,
}

pub use crate::live_report::LaneView;

/// Where an engine's lanes take their requests from, in arrival order.
pub trait LaneFeed {
    /// The oldest waiting request. `idle`: no lane of the engine is busy; with nothing waiting
    /// the feed then ends the session (`FeedHead::End`, atomically with new arrivals, which
    /// start a new session from then on).
    fn head(&mut self, idle: bool) -> FeedHead;
    /// Takes the request `head` described last; `None` when it has left the line since.
    fn take(&mut self) -> Option<LaneJob>;
    /// The lanes changed (state, request, progress).
    fn lanes(&mut self, view: &[LaneView]);
}

/// Serves the requests of `feed` one at a time with `generate_cancellable`: the lane loop of an
/// engine without batched steps (one lane).
pub fn serve_lanes_serially(
    eng: &mut (impl GenEngine + ?Sized),
    feed: &mut dyn LaneFeed,
) -> Result<(), String> {
    loop {
        match feed.head(true) {
            FeedHead::End => return Ok(()),
            FeedHead::Empty => continue,
            FeedHead::Job { .. } => {}
        }
        let Some(job) = feed.take() else { continue };
        let LaneJob {
            id,
            prompt,
            params,
            images,
            audio,
            cancel,
            mut out,
        } = job;
        let had_images = images.as_ref().is_some_and(|v| !v.is_empty());
        feed.lanes(&[LaneView {
            state: "prefill",
            job: Some(id),
            prompt_tokens: prompt.len() as u64,
            busy: true,
            ..LaneView::default()
        }]);
        out(LaneOut::Started {
            lane: 0,
            steps: lane_feed_steps(eng),
        });
        let set = match images {
            Some(im) => eng.set_request_images(im),
            None => Ok(()),
        };
        let set = match set {
            Ok(()) => match audio {
                Some(clips) if !clips.is_empty() => eng.set_request_audio(clips).inspect_err(|_| {
                    if had_images {
                        let _ = eng.set_request_images(Vec::new());
                    }
                    let _ = eng.set_request_audio(Vec::new());
                }),
                _ => Ok(()),
            },
            Err(e) => {
                if had_images {
                    let _ = eng.set_request_images(Vec::new());
                }
                Err(e)
            }
        };
        let report = set.and_then(|()| {
            generate_in_lane(eng, &mut out, |e, on_token| {
                e.generate_cancellable(&prompt, &params, Some(&cancel), on_token)
            })
        });
        let done = LaneDone {
            report,
            vision: eng.last_vision_report().filter(|_| had_images),
            prefix: eng.prefix_stats(),
            host_tier: eng.host_tier_facts(),
        };
        out(LaneOut::Done(Box::new(done)));
        feed.lanes(&[LaneView {
            state: "free",
            ..LaneView::default()
        }]);
    }
}

/// Common interface of every live Gaudi 2 text-generation engine, so the CLI and the server
/// dispatch on the model family instead of naming a concrete engine type.
pub trait GenEngine: Send {
    /// Synapse device already acquired by this engine. The caller must exclude
    /// engine release, replacement and inference for the whole decoder session.
    /// Direct and mock engines have no Synapse device to lend.
    fn media_device_id(&self) -> Option<u32> {
        None
    }

    /// Exclusive, idle engine only. A device error requires disposal before another request.
    fn patch_weights(&mut self, _selection: &crate::weight_patch::Selection) -> Result<(), crate::weight_patch::LiveError> {
        Err(crate::weight_patch::LiveError::Rejected("live weight patches are unavailable on this engine".into()))
    }
    fn spec(&self) -> &ModelSpec;
    fn max_ctx(&self) -> u64;
    /// Exact 5-category HBM ledger bytes `[weights, kv, state, scratch, workspace]`.
    fn hbm_bytes(&self) -> [u64; 5];
    /// Runs prefill + decode, calling `on_token` per generated token. Implementations check
    /// `cancel` only between synced launches so no Synapse launch is left queued.
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String>;

    /// Reads the prompt `ids` ahead, the start of the next turn of the chat whose last prompt was `last`,
    /// for a request that may never come ([`shared::prefix_cache::Reuse::Ahead`]). It gives way behind the
    /// next prompt block once `cancel` is set, and what it read until then stays. `None`: nothing was
    /// read, because the card does not hold that chat any more. `steer`: on a model served with steering
    /// the control that switches it off for this prompt, whatever the server's is. An engine of several lanes
    /// has to find the chat's own; this one knows of none.
    fn read_ahead(&mut self, _last: &[i32], ids: &[i32], steer: Option<crate::steer::Request>, cancel: &AtomicBool) -> Result<Option<GenReport>, String> {
        // TODO(rusty-bends-overhaul): an engine of several lanes that does not look for the chat's reads nothing.
        if self.lanes() > 1 {
            return Ok(None);
        }
        read_rows_ahead(self, ids, steer, cancel).map(Some)
    }

    /// Reader of the engine's measured live `profile` block (`None`: the engine reports none).
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        None
    }

    /// Whether this engine serves embeddings instead of generative completions.
    fn is_embedding(&self) -> bool {
        false
    }

    /// Computes normalized embeddings for a batch of tokenized sequences.
    fn embed_batch(
        &mut self,
        _inputs: &[Vec<i32>],
        _opts: &EmbedOpts,
        _cancel: Option<&AtomicBool>,
    ) -> Result<EmbedReport, String> {
        Err("model does not support embeddings".into())
    }

    /// The images of every text of the next [`Self::embed_batch`], whose ids hold their pad tokens.
    fn set_embed_images(&mut self, images: Vec<Vec<crate::vision::PreparedImage>>) -> Result<(), String> {
        if images.iter().any(|own| !own.is_empty()) {
            return Err("this engine embeds texts only".into());
        }
        Ok(())
    }

    /// The speculative runtime the engine was loaded with (`None`: every request is `K = 0`).
    fn spec_info(&self) -> Option<shared::spec::SpecInfo> {
        None
    }

    /// Wall time of the device state reset that preceded the last request, in ms. It runs
    /// before the prefill timer starts, so it is not part of the report's `ttft_ms`.
    fn last_reset_ms(&self) -> f64 {
        0.0
    }

    /// Whether a fatal stream-drain failure poisoned this engine instance so it must be dropped.
    fn is_poisoned(&self) -> bool {
        false
    }

    /// Optional shared teardown error slot populated if `Drop` cannot confirm clean device release.
    fn teardown_status(&self) -> Option<std::sync::Arc<std::sync::Mutex<Option<String>>>> {
        None
    }

    /// Vision geometry when the engine was loaded with image input (`None` otherwise).
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        None
    }
    /// Hands the images of the NEXT `generate_cancellable` call to the engine, in prompt order
    /// (the prompt holds one expanded image-pad run per image).
    fn set_request_images(
        &mut self,
        _images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        Err("this engine has no image input".into())
    }
    /// Vision timings of the last request (`None` if it had no images).
    fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        None
    }
    /// Image embeddings of the last image request (`tokens x hidden` BF16).
    fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        Err("this engine has no image input".into())
    }
    /// Releases per-request host vision embeddings once the request has finished (no-op for card
    /// vision or engines without vision).
    fn release_vision_embeddings(&mut self) {}
    /// What the engine takes of audio when it was loaded with audio input (`None` otherwise).
    fn audio_budget(&self) -> Option<gemma4::audio::AudioBudget> {
        None
    }
    /// Hands the audio clips of the NEXT `generate_cancellable` call to the engine, in prompt
    /// order (the prompt holds one expanded audio-placeholder run per clip).
    fn set_request_audio(&mut self, clips: Vec<crate::audio::ClipFeatures>) -> Result<(), String> {
        if clips.is_empty() {
            Ok(())
        } else {
            Err("this model has no audio input".into())
        }
    }
    /// Audio embeddings of the last request's clips (`tokens x hidden` BF16).
    fn read_audio_embeddings(&mut self) -> Result<Vec<u8>, String> {
        Err("this engine has no audio input".into())
    }
    /// Turns the loaded drafter off (`false`) or on again for the requests that follow, so one
    /// process can produce a request's non-speculative stream and its speculative one.
    fn set_speculative(&mut self, _on: bool) -> Result<(), String> {
        Err("this engine cannot switch speculative decoding per request".into())
    }
    /// FP8 activation-scale table gathered by a calibration load (`EngineConfig::fp8_calibrate`):
    /// the running maxima over every prefill run so far. `None`: not a calibration load.
    fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        None
    }
    /// K/V calibration load (`EngineConfig::kv_calibrate`): reads the trunk's caches back after a
    /// request whose prompt had `rows` positions and folds their per-head maxima in.
    fn kv_measure(&mut self, _rows: u64) -> Result<(), String> {
        Err("this engine has no K/V calibration pass".into())
    }
    /// The running K/V calibration of a calibration load (`None`: not one).
    fn kv_calibration(&self) -> Option<crate::core::kv_cache::KvCalibration> {
        None
    }
    /// Prefix reuse across requests: the positions the engine keeps to resume a prefill from
    /// and what its requests took over (`None`: this engine prefills every prompt whole).
    fn prefix_stats(&self) -> Option<shared::prefix_cache::PrefixStats> {
        None
    }
    /// Loaded activation steering handle, if this engine was opened with `--steer`.
    fn steer_patch(&self) -> Option<std::sync::Arc<crate::steer::Steering>> {
        None
    }
    #[doc(hidden)]
    fn decode_recipes(&self) -> Vec<DecodeRecipe> {
        Vec::new()
    }
    #[doc(hidden)]
    fn prepare_decode_recipe(&self, _job: &DecodeRecipe) -> Result<PreparedDecodeRecipe, String> {
        Err("this engine has no deferred decode recipes".into())
    }
    /// Work for the time between two requests (the host-RAM tier's save). `waiting`: how many
    /// requests wait for the card now; the work gives way once one does.
    fn idle_work(&mut self, _waiting: &dyn Fn() -> u64) {}
    /// Called before the engine is dropped to release the card: what is worth keeping goes to
    /// host memory, and nothing is left queued on the device.
    fn before_release(&mut self) {}
    /// The host-RAM tier of this engine: measured rates, entry sizes, the last request
    /// (`None`: it has none).
    fn host_tier_facts(&self) -> Option<shared::tier_report::TierFacts> {
        None
    }
    /// Every part of the weights with the format this engine loaded it in, for a family whose
    /// load decides more parts than the two flags of its spec say (empty: the spec says all).
    fn weight_parts(&self) -> Vec<(&'static str, String)> {
        Vec::new()
    }
    /// The least tokens of a prompt that this engine reads together with those of the alias's other cards
    /// (`None`: it reads alone).
    fn reads_together(&self) -> Option<usize> {
        None
    }
    /// Requests the engine runs at once (its lanes, `--parallel`).
    fn lanes(&self) -> usize {
        1
    }
    /// Whether this engine's vision path shares mutable decode RoPE tables across lanes.
    ///
    /// Returns `true` by default so engines without per-lane decoder M-RoPE serialize image
    /// requests via `ln_vision_exclusive`. Multi-lane engines that give each lane private decode
    /// RoPE return `false` to admit concurrent vision requests.
    fn vision_shares_decode_rope(&self) -> bool {
        true
    }
    /// Whether each lane has the images and audio clips of its own request, so that such a request
    /// runs beside the others and not alone.
    fn lanes_keep_media(&self) -> bool {
        false
    }
    /// Serves the requests of `feed` until it ends the session: each request in a lane of its
    /// own, the decoding lanes stepped together. An engine without batched steps runs them one
    /// at a time. Every request taken gets its `Done`, also when this returns an error.
    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Result<(), String> {
        serve_lanes_serially(self, feed)
    }
}

impl GenEngine for qwen3::Qwen3Engine {
    fn media_device_id(&self) -> Option<u32> {
        Some(self.synapse_device_id())
    }

    fn decode_recipes(&self) -> Vec<DecodeRecipe> {
        qwen3::Qwen3Engine::decode_recipes(self)
    }
    fn prepare_decode_recipe(&self, job: &DecodeRecipe) -> Result<PreparedDecodeRecipe, String> {
        qwen3::Qwen3Engine::prepare_decode_recipe(self, job)
    }
    fn spec(&self) -> &ModelSpec {
        qwen3::Qwen3Engine::spec(self)
    }
    fn max_ctx(&self) -> u64 {
        qwen3::Qwen3Engine::max_ctx(self)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        qwen3::Qwen3Engine::hbm_bytes(self)
    }
    fn is_poisoned(&self) -> bool {
        qwen3::Qwen3Engine::is_poisoned(self)
    }
    fn teardown_status(&self) -> Option<std::sync::Arc<std::sync::Mutex<Option<String>>>> {
        qwen3::Qwen3Engine::teardown_status(self)
    }
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        qwen3::Qwen3Engine::generate_cancellable(self, prompt_ids, params, cancel, on_token)
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        Some(qwen3::Qwen3Engine::live_profile(self))
    }
    fn spec_info(&self) -> Option<shared::spec::SpecInfo> {
        qwen3::Qwen3Engine::spec_info(self)
    }
    fn last_reset_ms(&self) -> f64 {
        qwen3::Qwen3Engine::last_reset_ms(self)
    }
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        qwen3::Qwen3Engine::vision_spec(self)
    }
    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        qwen3::Qwen3Engine::set_request_images(self, images)
    }
    fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        qwen3::Qwen3Engine::last_vision_report(self).cloned()
    }
    fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        qwen3::Qwen3Engine::read_vision_embeddings(self)
    }
    fn release_vision_embeddings(&mut self) {
        qwen3::Qwen3Engine::release_vision_embeddings(self);
    }
    fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        qwen3::Qwen3Engine::fp8_calibration(self)
    }
    fn kv_measure(&mut self, rows: u64) -> Result<(), String> {
        qwen3::Qwen3Engine::kv_measure(self, rows)
    }
    fn kv_calibration(&self) -> Option<crate::core::kv_cache::KvCalibration> {
        qwen3::Qwen3Engine::kv_calibration(self)
    }
    fn prefix_stats(&self) -> Option<shared::prefix_cache::PrefixStats> {
        qwen3::Qwen3Engine::prefix_stats(self)
    }
    fn idle_work(&mut self, waiting: &dyn Fn() -> u64) {
        qwen3::Qwen3Engine::idle_work(self, waiting)
    }
    fn before_release(&mut self) {
        qwen3::Qwen3Engine::before_release(self)
    }
    fn host_tier_facts(&self) -> Option<shared::tier_report::TierFacts> {
        qwen3::Qwen3Engine::host_tier_facts(self)
    }
    fn lanes(&self) -> usize {
        qwen3::Qwen3Engine::lanes(self)
    }
    fn vision_shares_decode_rope(&self) -> bool {
        qwen3::Qwen3Engine::vision_shares_decode_rope(self)
    }
    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Result<(), String> {
        if qwen3::Qwen3Engine::lanes(self) > 1 {
            qwen3::Qwen3Engine::serve_lanes(self, feed)
        } else {
            serve_lanes_serially(self, feed)
        }
    }
}

impl GenEngine for gemma4::Gemma4Engine {
    fn media_device_id(&self) -> Option<u32> {
        Some(self.synapse_device_id())
    }

    fn patch_weights(&mut self, selection: &crate::weight_patch::Selection) -> Result<(), crate::weight_patch::LiveError> {
        self.switch_weights(selection)
    }
    fn decode_recipes(&self) -> Vec<DecodeRecipe> {
        gemma4::Gemma4Engine::decode_recipes(self)
    }
    fn prepare_decode_recipe(&self, job: &DecodeRecipe) -> Result<PreparedDecodeRecipe, String> {
        gemma4::Gemma4Engine::prepare_decode_recipe(self, job)
    }
    fn spec(&self) -> &ModelSpec {
        gemma4::Gemma4Engine::spec(self)
    }
    fn max_ctx(&self) -> u64 {
        gemma4::Gemma4Engine::max_ctx(self)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        gemma4::Gemma4Engine::hbm_bytes(self)
    }
    fn teardown_status(&self) -> Option<std::sync::Arc<std::sync::Mutex<Option<String>>>> {
        gemma4::Gemma4Engine::teardown_status(self)
    }
    fn is_poisoned(&self) -> bool {
        gemma4::Gemma4Engine::is_poisoned(self)
    }
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        gemma4::Gemma4Engine::generate_cancellable(self, prompt_ids, params, cancel, on_token)
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        Some(gemma4::Gemma4Engine::live_profile(self))
    }
    fn spec_info(&self) -> Option<shared::spec::SpecInfo> {
        gemma4::Gemma4Engine::spec_info(self)
    }
    fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        gemma4::Gemma4Engine::fp8_calibration(self)
    }
    fn set_speculative(&mut self, on: bool) -> Result<(), String> {
        gemma4::Gemma4Engine::set_speculative(self, on)
    }
    fn lanes(&self) -> usize {
        gemma4::Gemma4Engine::lanes(self)
    }
    fn vision_shares_decode_rope(&self) -> bool {
        gemma4::Gemma4Engine::vision_shares_decode_rope(self)
    }
    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Result<(), String> {
        if gemma4::Gemma4Engine::lanes(self) > 1 {
            gemma4::Gemma4Engine::serve_lanes(self, feed)
        } else {
            serve_lanes_serially(self, feed)
        }
    }
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        gemma4::Gemma4Engine::vision_spec(self)
    }
    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        gemma4::Gemma4Engine::set_request_images(self, images)
    }
    fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        gemma4::Gemma4Engine::last_vision_report(self)
    }
    fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        gemma4::Gemma4Engine::read_vision_embeddings(self)
    }
    fn audio_budget(&self) -> Option<gemma4::audio::AudioBudget> {
        gemma4::Gemma4Engine::audio_budget(self)
    }
    fn set_request_audio(&mut self, clips: Vec<crate::audio::ClipFeatures>) -> Result<(), String> {
        gemma4::Gemma4Engine::set_request_audio(self, clips)
    }
    fn read_audio_embeddings(&mut self) -> Result<Vec<u8>, String> {
        gemma4::Gemma4Engine::read_audio_embeddings(self)
    }
}

impl GenEngine for inkling2::Inkling2Engine {
    fn media_device_id(&self) -> Option<u32> {
        Some(self.synapse_device_id())
    }

    fn decode_recipes(&self) -> Vec<DecodeRecipe> {
        inkling2::Inkling2Engine::decode_recipes(self)
    }
    fn prepare_decode_recipe(&self, job: &DecodeRecipe) -> Result<PreparedDecodeRecipe, String> {
        inkling2::Inkling2Engine::prepare_decode_recipe(self, job)
    }
    fn spec(&self) -> &ModelSpec {
        inkling2::Inkling2Engine::spec(self)
    }
    fn max_ctx(&self) -> u64 {
        inkling2::Inkling2Engine::max_ctx(self)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        inkling2::Inkling2Engine::hbm_bytes(self)
    }
    fn lanes(&self) -> usize {
        inkling2::Inkling2Engine::lanes(self)
    }
    fn serve_lanes(&mut self, feed: &mut dyn LaneFeed) -> Result<(), String> {
        inkling2::Inkling2Engine::serve_lanes(self, feed)
    }
    fn is_poisoned(&self) -> bool {
        inkling2::Inkling2Engine::is_poisoned(self)
    }
    fn teardown_status(&self) -> Option<std::sync::Arc<std::sync::Mutex<Option<String>>>> {
        inkling2::Inkling2Engine::teardown_status(self)
    }
    fn generate_cancellable(
        &mut self,
        prompt_ids: &[i32],
        params: &GenParams,
        cancel: Option<&AtomicBool>,
        on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        inkling2::Inkling2Engine::generate_cancellable(self, prompt_ids, params, cancel, on_token)
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        Some(inkling2::Inkling2Engine::live_profile(self))
    }
    fn prefix_stats(&self) -> Option<shared::prefix_cache::PrefixStats> {
        inkling2::Inkling2Engine::prefix_stats(self)
    }
    fn spec_info(&self) -> Option<shared::spec::SpecInfo> {
        inkling2::Inkling2Engine::spec_info(self)
    }
    fn fp8_calibration(&self) -> Option<crate::engine::fp8_graph::ActCalibrator> {
        inkling2::Inkling2Engine::fp8_calibration(self)
    }
    fn vision_spec(&self) -> Option<&crate::vision::VisionSpec> {
        inkling2::Inkling2Engine::vision_spec(self)
    }
    fn set_request_images(
        &mut self,
        images: Vec<crate::vision::PreparedImage>,
    ) -> Result<(), String> {
        inkling2::Inkling2Engine::set_request_images(self, images)
    }
    fn last_vision_report(&self) -> Option<crate::vision::VisionReport> {
        inkling2::Inkling2Engine::last_vision_report(self)
    }
    fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        inkling2::Inkling2Engine::read_vision_embeddings(self)
    }
}

impl GenEngine for embed::Qwen3EmbedEngine {
    fn spec(&self) -> &ModelSpec {
        embed::Qwen3EmbedEngine::spec(self)
    }
    fn max_ctx(&self) -> u64 {
        embed::Qwen3EmbedEngine::max_ctx(self)
    }
    fn hbm_bytes(&self) -> [u64; 5] {
        embed::Qwen3EmbedEngine::hbm_bytes(self)
    }
    fn is_embedding(&self) -> bool {
        true
    }
    fn live_profile(&self) -> Option<crate::live_report::ProfileHandle> {
        Some(embed::Qwen3EmbedEngine::live_profile(self))
    }
    fn is_poisoned(&self) -> bool {
        embed::Qwen3EmbedEngine::is_poisoned(self)
    }
    fn teardown_status(&self) -> Option<std::sync::Arc<std::sync::Mutex<Option<String>>>> {
        embed::Qwen3EmbedEngine::teardown_status(self)
    }
    fn before_release(&mut self) {
        embed::Qwen3EmbedEngine::before_release(self)
    }
    fn generate_cancellable(
        &mut self,
        _prompt_ids: &[i32],
        _params: &GenParams,
        _cancel: Option<&AtomicBool>,
        _on_token: &mut dyn FnMut(i32),
    ) -> Result<GenReport, String> {
        Err("embedding model does not support text generation; use /v1/embeddings or --embed".into())
    }
    fn embed_batch(
        &mut self,
        inputs: &[Vec<i32>],
        opts: &EmbedOpts,
        cancel: Option<&AtomicBool>,
    ) -> Result<EmbedReport, String> {
        embed::Qwen3EmbedEngine::embed_batch(self, inputs, opts, cancel)
    }
}

/// Most lanes an engine is loaded with (`--parallel`): the batched step graphs carry one
/// attention and recurrence subgraph per lane.
pub use crate::core::lanes::MAX_LANES;
/// Maximum concurrent request parallelism (`--parallel`) advertised for embedding models.
pub const MAX_EMBED_LANES: u64 = 64;

/// What the verified lane rule (`ln_moe_lanes_ok`) asks of a mixture-of-experts load.
#[derive(Debug, Clone, Copy, Default)]
pub struct MoeLanes {
    /// Lanes were asked for (`--moe-lanes`; defaults to `true`, `--moe-lanes <id>=off` opts out).
    pub asked: bool,
    /// The experts run routed (`--moe-form routed`).
    pub routed: bool,
    /// The experts are held to a cap (`--moe-cache-mb`), in whatever form.
    pub cached: bool,
    /// The expert cache keeps every expert on the card without host slots (`moe_pack::tier_batches`).
    pub cache_batches: bool,
    /// Target FP8 calibration is enabled (shares single-stream calibration state).
    pub fp8_calibrate: bool,
    /// Drafter FP8 calibration is enabled (shares single-stream calibration state).
    pub draft_fp8_calibrate: bool,
    /// `GAUDIUM_IK_STEP_PREFILL=1` debug path requested (runs single-stream step prefill).
    pub step_prefill: bool,
    /// `GAUDIUM_IK_VERIFY_CHECK` row width requested (`0` when disabled).
    pub verify_check: u64,
    /// `GAUDIUM_IK_DUMP` debug tensor dump directory configured.
    pub dump_on: bool,
    /// `GAUDIUM_IK_MTP_DUMP` debug drafter dump directory configured.
    pub mtp_dump_on: bool,
    /// Configured drafter kind (`None` when K=0).
    pub draft_kind: Option<crate::verified::DraftKind>,
}

/// Does the engine of this model have batched steps for several lanes (`--parallel`) that a load
/// with drafter `d` may run? Each family answers with its own rule: the Qwen3 / Qwen3.5 /
/// Qwen3.8 engine's mixture-of-experts loads by the verified `ln_moe_lanes_ok` (K=0, MTP, and
/// DFlash2 batch across dense or routed forms, including uncached or on-card `Packed`/`Hot`
/// caches without host slots), Qwen4-MoE by `lanes_policy_ok`, Gemma 4 by `g4l_lanes_allowed`,
/// Inkling 2 by `ikl_lanes_admit`, and Muse Glimmer with its DFlash2 drafter or none.
pub fn lanes_supported(spec: &ModelSpec, moe: MoeLanes, d: crate::verified::LaneDrafter) -> bool {
    match spec.family {
        ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => {
            crate::verified::ln_moe_lanes_ok(
                spec.is_moe(),
                moe.asked,
                moe.routed,
                moe.cached,
                moe.cache_batches,
                d,
            )
        }
        ModelFamily::Qwen4Moe => {
            crate::core::qwen4::lanes_policy_ok(moe.asked, moe.cached, false, d, false)
        }
        ModelFamily::Gemma4 => {
            let g4_drafter = match d {
                crate::verified::LaneDrafter::LdNone => crate::verified::G4LaneDrafter::G4LdNone,
                crate::verified::LaneDrafter::LdBatched => {
                    crate::verified::G4LaneDrafter::G4LdAssist
                }
                crate::verified::LaneDrafter::LdDSpine | crate::verified::LaneDrafter::LdOther => {
                    crate::verified::G4LaneDrafter::G4LdOther
                }
            };
            crate::verified::g4l_lanes_allowed(false, g4_drafter)
        }
        ModelFamily::Inkling2 => crate::verified::ikl_lanes_admit(
            moe.asked,
            moe.fp8_calibrate,
            moe.draft_fp8_calibrate,
            moe.step_prefill,
            moe.verify_check,
            moe.dump_on,
            moe.mtp_dump_on,
            moe.draft_kind.is_some(),
            moe.draft_kind.unwrap_or(crate::verified::DraftKind::DkOther),
            d,
        ),
        ModelFamily::MuseGlimmer | ModelFamily::NemoChonk => matches!(d, crate::verified::LaneDrafter::LdNone | crate::verified::LaneDrafter::LdBatched),
        // a drafter checkpoint is never served on its own; Qwen3 MoE (plain Qwen3 attention with
        // routed experts) loads the Qwen engine, whose batched steps were not built or measured
        // for it
        ModelFamily::Gemma4Assistant | ModelFamily::Qwen3Moe => false,
    }
}

/// The kind of drafter the verified lane rule (`ln_drafter_ok`) judges: none, DSpine, DFlash2
/// or an MTP chain with the checkpoint or the replay form of the verify rows (the forms the batched speculative
/// steps are built for), or another. `kind`: the load's drafter, if it has one. The engine and
/// the server both ask this, so they agree on which loads get lanes.
pub fn lane_drafter(
    kind: Option<crate::verified::DraftKind>,
    verify: step_opts::GdnVerify,
) -> crate::verified::LaneDrafter {
    // (the batched speculative steps are built for the checkpointed and the replayed verify rows)
    crate::verified::ln_lane_kind(
        kind.is_some(),
        kind.unwrap_or(crate::verified::DraftKind::DkOther),
        matches!(
            verify,
            step_opts::GdnVerify::Checkpoint | step_opts::GdnVerify::Replay
        ),
    )
}

/// The verify form of a load of `lanes` lanes with step options `opts` (the verified
/// `ln_lane_verify`): the form asked for, else for several lanes the replay form, else the
/// default. The engine and the server both ask this.
pub fn lane_verify(opts: &step_opts::StepOpts, lanes: u64) -> step_opts::GdnVerify {
    use crate::verified::VerifyForm;
    use step_opts::GdnVerify;
    let form = match opts.gdn_verify {
        GdnVerify::Checkpoint => VerifyForm::VfCheckpoint,
        GdnVerify::Replay => VerifyForm::VfReplay,
        GdnVerify::Mme => VerifyForm::VfMme,
    };
    match crate::verified::ln_lane_verify(opts.gdn_verify_asked, form, lanes) {
        VerifyForm::VfCheckpoint => GdnVerify::Checkpoint,
        VerifyForm::VfReplay => GdnVerify::Replay,
        VerifyForm::VfMme => GdnVerify::Mme,
    }
}

/// Whether the engine of `family`, served with `lanes` lanes, applies a request's sampling
/// penalties, logit bias and structured output (`sampler_penalty` / `grammar`): the Qwen3 /
/// Qwen3.5 / Qwen3.8, Qwen4-MoE, Gemma 4 and Inkling 2 engines both single-stream and with lanes,
/// via the host-picked `K = 0` path (a lane's batched `K = 0` step keeps its rows), plus Muse
/// Glimmer one-lane (its request's own picker, drafter kept) and batched. The server gates
/// requests with `verified::pen_path_allowed` on this. (No family needs the lanes for its answer today.)
pub fn applies_penalties(family: ModelFamily, _lanes: usize) -> bool {
    match family {
        ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen35Moe
        | ModelFamily::Qwen4Moe
        | ModelFamily::MuseGlimmer
        | ModelFamily::Gemma4
        | ModelFamily::Inkling2
        | ModelFamily::NemoChonk => true,
        ModelFamily::Gemma4Assistant => false,
    }
}

/// Whether the Direct engine of `family` masks a checkpoint's `suppress_tokens` in its logits on
/// the card. The others take them as bans of every request (`Penalties::ban`), which every Direct
/// engine applies on the host, the same way at `K = 0` and with a drafter.
pub fn direct_masks_suppressed(family: ModelFamily) -> bool {
    matches!(family, ModelFamily::Gemma4)
}

/// Whether a Direct load keeps FP8 values beside BF16 keys. `m`: the load's own description, which its
/// admission returned: its worker is told what this says ([`kv_word`]), and the server shows it.
// TODO(rusty-bends-overhaul): true exactly when the load's layout has FP8 values beside BF16 keys.
pub(crate) fn fp8_values(m: &ModelSpec) -> bool {
    match m.family {
        ModelFamily::MuseGlimmer => m.fp8_weights && !m.bf16_values,
        ModelFamily::Qwen4Moe => m.fp8_values,
        _ => qwen3::direct::fp8_values(m),
    }
}

/// Puts the values of a Direct load into its model's description, where more than the model and its own
/// formats decides them. `cfg`, the load, is made from the checkpoint's files: the server asks once, when it
/// registers the model. A choice the admission refuses has no FP8 values.
pub(crate) fn settle_values(m: &mut ModelSpec, cfg: impl FnOnce() -> EngineConfig) {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if m.family == ModelFamily::MuseGlimmer {
        m.bf16_values = !muse_glimmer::direct::formats_of(&cfg()).is_ok_and(|f| f.values8);
    }
}

/// [`fp8_values`] of a load that has not been admitted yet, `asked` as `--kv-cache` names the values.
/// `m`: the registered model ([`settle_values`]) with the formats of its load. Reads no file.
pub(crate) fn planned_fp8_values(m: ModelSpec, asked: Option<bool>) -> bool {
    match m.family {
        ModelFamily::MuseGlimmer => fp8_values(&m),
        ModelFamily::Qwen4Moe => asked == Some(true),
        _ => qwen3::direct::with_values(m, asked).is_ok_and(|m| fp8_values(&m)),
    }
}

/// The K/V format of the load that `m` describes, as its worker is told it.
pub(crate) fn kv_word(m: &ModelSpec) -> u8 {
    crate::core::kv_cache::word(m.kv_dtype, Some(fp8_values(m)))
}

/// The model description of a checkpoint directory (`config.json`) or a GGUF model (built from
/// its metadata: `model_text::ModelText::spec`).
pub fn model_spec(model: &std::path::Path) -> Result<ModelSpec, String> {
    crate::model_text::ModelText::open(model)
        .and_then(|t| t.spec())
        .map_err(|e| format!("load config.json: {e}"))
}

fn check_bucket_target(cfg: &EngineConfig, spec: &ModelSpec) -> Result<(), String> {
    if crate::mme::start::started().is_some_and(|s| s.buckets_requested)
        && !mme_moe::bucket_target_allowed(spec, cfg.mixed_bucket_server)
    {
        return Err("--mme-buckets-v2 requires Qwen4-35B-A3B".into());
    }
    Ok(())
}

/// Refuses `--rope-scaling yarn` for a model whose engine has no extended positions.
fn check_rope_scaling(cfg: &EngineConfig, spec: &ModelSpec) -> Result<(), String> {
    match spec.family {
        ModelFamily::Qwen3 | ModelFamily::Qwen3Moe | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe
            if !(spec.is_embedding || cfg.embed_mode) => Ok(()),
        other => rope::check_setting_taken(cfg.rope_scaling, &format!("{other:?}")),
    }
}

/// Loads the engine matching the model family declared in `<model_dir>/config.json` or GGUF metadata.
pub fn load_engine(cfg: &EngineConfig) -> Result<Box<dyn GenEngine>, String> {
    use crate::core::kv_cache::check_engine_setting_taken;
    let spec = model_spec(&cfg.model_dir)?;
    if cfg.weight_patch.is_some() || !cfg.live_patches.is_empty() {
        crate::weight_patch::validate_model(&cfg.model_dir, &spec)?;
        if cfg.fp8_calibrate {
            return Err("--weight-patch cannot be used for calibration".into());
        }
    }
    if cfg.ple_tier.is_some()
        && spec
            .qwen4
            .as_ref()
            .is_none_or(|q| q.ple_layer_ids.is_empty())
    {
        return Err("--ple-tier requires a Qwen4 model with per-layer embeddings".into());
    }
    if (std::env::var_os("GAUDIUM_Q4_CAPTURE_W12").is_some()
        || std::env::var_os("GAUDIUM_Q4_CAPTURE_HOT").is_some())
        && spec.family != ModelFamily::Qwen4Moe
    {
        return Err("Direct capture requires Qwen4-35B-A3B".into());
    }
    check_bucket_target(cfg, &spec)?;
    if spec.is_embedding || cfg.embed_mode {
        if spec.family != ModelFamily::Qwen3 {
            return Err(format!(
                "embedding engine supports Qwen3 / Qwen3-VL dense models only, got {:?}",
                spec.family
            ));
        }
        check_rope_scaling(cfg, &spec)?;
        return Ok(Box::new(embed::Qwen3EmbedEngine::load(cfg)?));
    }
    if cfg.embed_pooling.is_some() {
        return Err("--pooling requires an embedding model (or --embeddings)".into());
    }
    // an option this model's engine cannot honour is refused (one model) or reported off (a
    // server of several), never dropped silently
    option_support::check_load(cfg, spec.family)?;
    check_rope_scaling(cfg, &spec)?;
    if crate::gguf::looks_like_gguf(&cfg.model_dir) {
        let g = crate::gguf::Gguf::open(&cfg.model_dir).map_err(|e| format!("open GGUF: {e}"))?;
        if inkling2::gguf_source::is_family(&g) {
            drop(g);
            check_engine_setting_taken(true, false, cfg.kv_dtype, "Inkling 2")?;
            return Ok(Box::new(inkling2::Inkling2Engine::load(cfg)?));
        }
        if crate::gguf::qwen35::is_family(&g) || crate::gguf::qwen3::is_family(&g) {
            drop(g);
            return Ok(Box::new(qwen3::Qwen3Engine::load(cfg)?));
        }
        return Err(format!(
            "no live Gaudi 2 engine loads a GGUF file of architecture '{}' yet",
            g.arch()
        ));
    }
    match spec.family {
        // (a Qwen3 MoE checkpoint reaches the Qwen engine, which refuses a shape it has no
        // kernels for with the shape it got)
        ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen35Moe => Ok(Box::new(qwen3::Qwen3Engine::load(cfg)?)),
        ModelFamily::Qwen4Moe => {
            check_engine_setting_taken(false, false, cfg.kv_dtype, "Qwen4-MoE")?;
            Ok(Box::new(qwen4::Qwen4Engine::load(cfg)?))
        }
        // [kv8] these engines' graphs have no FP8 attention
        // (these engines have no step taps: a feature asked for is off for them on a server of
        // several models, and says so; otherwise the load is refused, never served silently without it)
        ModelFamily::Gemma4 => {
            check_engine_setting_taken(false, false, cfg.kv_dtype, "Gemma 4")?;
            Ok(Box::new(gemma4::Gemma4Engine::load(cfg)?))
        }
        ModelFamily::Inkling2 => {
            check_engine_setting_taken(true, false, cfg.kv_dtype, "Inkling 2")?;
            Ok(Box::new(inkling2::Inkling2Engine::load(cfg)?))
        }
        other => Err(format!(
            "no live Gaudi 2 engine is wired up for model family {other:?} yet"
        )),
    }
}

/// One request of a `--build-cache` run (`--generate` options): its prompt, with the image rows
/// laid out, and its images. An engine whose recipes depend on a request compiles that request's
/// recipes too.
pub struct BuildRequest<'a> {
    pub prompt: &'a [i32],
    pub images: &'a [crate::vision::PreparedImage],
}

/// Engines that read every emitted token's logits row out for per-token log-probabilities
/// (`GenParams::logprobs`): the Qwen3 / Qwen3.5 / Qwen3.8 engine (single-stream and in lanes)
/// and Qwen4-MoE (single-stream and in lanes), Muse Glimmer (one lane and batched), and Gemma 4
/// and Inkling 2 (single-stream and in lanes), whose logprob requests run `K = 0` steps: the plain
/// loop, synchronised on every row, or a lane's batched `K = 0` step, whose rows are kept.
pub fn has_logprob_readout(family: ModelFamily, _lanes: usize) -> bool {
    match family {
        ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen35Moe
        | ModelFamily::Qwen4Moe
        | ModelFamily::Gemma4
        | ModelFamily::Inkling2
        | ModelFamily::MuseGlimmer
        | ModelFamily::NemoChonk => true,
        ModelFamily::Gemma4Assistant => false,
    }
}

/// Whether a speculative step of `family`'s engine, on one lane with a chain drafter, reads the
/// log-probabilities of the tokens it emits (`slot_uses_spec_req`'s `spec_logprobs_ok`): the
/// Qwen3 / Qwen3.5 / Qwen3.8 engine does, and so does Muse Glimmer (its verifier hands the rows
/// to the request's picker in order); Qwen4-MoE, Gemma 4 and Inkling 2 run such a request at
/// `K = 0`. Every family answers.
pub fn spec_logprobs(family: ModelFamily) -> bool {
    match family {
        ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen35Moe
        | ModelFamily::MuseGlimmer
        | ModelFamily::NemoChonk => true,
        ModelFamily::Qwen4Moe
        | ModelFamily::Gemma4
        | ModelFamily::Gemma4Assistant
        | ModelFamily::Inkling2 => false,
    }
}

/// Whether `family`'s engine takes the draft options' lookup rows beside a chain drafter's block
/// (`--draft-lookup`: one wider step after the drafter's own widths). The Qwen3 / Qwen3.5 /
/// Qwen3.8 engine does; the others' speculative steps have no lookup tail. Every family answers.
pub fn chain_takes_lookup_rows(family: ModelFamily) -> bool {
    match family {
        ModelFamily::Qwen3 | ModelFamily::Qwen3Moe | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => true,
        ModelFamily::Qwen4Moe
        | ModelFamily::Gemma4
        | ModelFamily::Gemma4Assistant
        | ModelFamily::Inkling2
        | ModelFamily::MuseGlimmer
        | ModelFamily::NemoChonk => false,
    }
}

/// Engines that can run one request without their drafter (`GenParams::non_speculative`, a
/// request's `gaudium_method: "0"`) while the requests beside it keep speculating: every engine
/// served one request at a time, every Direct engine (`direct`: a lane proposes nothing for such a
/// request), and the lanes of the Qwen3 / Qwen3.5 / Qwen3.8, Qwen4-MoE and Inkling 2 engines (a
/// per-slot choice). Gemma 4 lanes on the graph path run every slot of a batched step with the
/// drafter or none, so they have no such request.
/// Every family is listed, so a new one states its answer. The verified rule that admits a
/// request's opt-out from this fact is `spec_off_admitted`.
pub fn spec_off_per_request(family: ModelFamily, lanes: usize, direct: bool) -> bool {
    direct || match family {
        ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen35Moe
        | ModelFamily::Qwen4Moe
        | ModelFamily::Inkling2
        | ModelFamily::MuseGlimmer
        | ModelFamily::NemoChonk => true,
        ModelFamily::Gemma4 | ModelFamily::Gemma4Assistant => lanes <= 1,
    }
}

/// Whether `family` has an off-card build (`build_cache`).
pub fn has_offcard_build(family: ModelFamily) -> bool {
    match family {
        ModelFamily::Qwen3
        | ModelFamily::Qwen3Moe
        | ModelFamily::Qwen35Dense
        | ModelFamily::Qwen35Moe
        | ModelFamily::Gemma4
        | ModelFamily::Qwen4Moe
        | ModelFamily::Inkling2 => true,
        ModelFamily::Gemma4Assistant | ModelFamily::MuseGlimmer | ModelFamily::NemoChonk => false,
    }
}

/// Fills the recipe cache for `cfg` and prints its device memory plan without opening the card
/// (`qwen3::Qwen3Engine::build_cache`, `gemma4::Gemma4Engine::build_cache`,
/// `inkling2::Inkling2Engine::build_cache`). Available for the
/// Qwen3 / Qwen3.5 / Qwen3.8 engine, Gemma 4, Qwen4-MoE, and Inkling 2; the Gemma 4 and Inkling 2
/// builds also compile the recipes of `requests` (the Qwen build covers every last tile of the first chunk itself).
pub fn build_cache(cfg: &EngineConfig, requests: &[BuildRequest]) -> Result<(), String> {
    let spec = model_spec(&cfg.model_dir)?;
    check_bucket_target(cfg, &spec)?;
    if cfg.ple_tier.is_some()
        && spec
            .qwen4
            .as_ref()
            .is_none_or(|q| q.ple_layer_ids.is_empty())
    {
        return Err("--ple-tier requires a Qwen4 model with per-layer embeddings".into());
    }
    if spec.is_embedding || cfg.embed_mode {
        if spec.family != ModelFamily::Qwen3 {
            return Err(format!(
                "embedding engine supports Qwen3 / Qwen3-VL dense models only, got {:?}",
                spec.family
            ));
        }
        check_rope_scaling(cfg, &spec)?;
        return embed::Qwen3EmbedEngine::build_cache(cfg);
    }
    if cfg.embed_pooling.is_some() {
        return Err("--pooling requires an embedding model (or --embeddings)".into());
    }
    check_rope_scaling(cfg, &spec)?;
    match spec.family {
        ModelFamily::Qwen3 | ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe => {
            qwen3::Qwen3Engine::build_cache(cfg)
        }
        ModelFamily::Gemma4 => {
            // [kv8] these engines' graphs have no FP8 attention (as `load_engine`)
            crate::core::kv_cache::check_engine_setting_taken(false, false, cfg.kv_dtype, "Gemma 4")?;
            gemma4::Gemma4Engine::build_cache(cfg, requests)
        }
        ModelFamily::Qwen4Moe => {
            crate::core::kv_cache::check_engine_setting_taken(false, false, cfg.kv_dtype, "Qwen4-MoE")?;
            qwen4::Qwen4Engine::build_cache(cfg)
        }
        ModelFamily::Inkling2 => {
            crate::core::kv_cache::check_engine_setting_taken(true, false, cfg.kv_dtype, "Inkling 2")?;
            inkling2::Inkling2Engine::build_cache(cfg, requests)
        }
        other => Err(format!(
            "--build-cache is not available for model family {other:?} yet"
        )),
    }
}

/// What a server's check of one model says before the server starts ([`launch_check`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LaunchCheck {
    /// Nothing known at the start rules the model out; the line says what was checked.
    Passed(String),
    /// No load of this configuration can succeed: the refusal, with its numbers.
    Refused(String),
}

/// Checks, without the card and without compiling, that a load of `cfg` is not already known
/// to fail on its context: the context is one the engine's kernels reach, and the smallest
/// device-memory plan a load can come to fits `card_hbm_bytes`, the card's whole user HBM
/// (`None` when no card is visible). `Ok(None)`: the model family has no such check and reports
/// at load. `Err`: the configuration could not be planned; the load reports that.
pub fn launch_check(
    cfg: &EngineConfig,
    card_hbm_bytes: Option<u64>,
) -> Result<Option<LaunchCheck>, String> {
    if crate::gguf::looks_like_gguf(&cfg.model_dir) {
        return Ok(None);
    }
    match model_spec(&cfg.model_dir)?.family {
        ModelFamily::Qwen35Dense | ModelFamily::Qwen35Moe
            if cfg.spec.as_ref().is_some_and(|sc| matches!(sc.method, qwen3::spec::SpecMethod::Mtp { .. })) =>
        {
            Ok(qwen3::spec::mtp::check_checkpoint(&cfg.model_dir).err().map(LaunchCheck::Refused))
        }
        ModelFamily::Qwen4Moe => qwen4::Qwen4Engine::launch_check(cfg, card_hbm_bytes).map(Some),
        _ => Ok(None),
    }
}

/// The model's own context limit (`max_position_embeddings` in `config.json`, looked up in
/// `text_config` for multimodal checkpoints, or a GGUF file's `<arch>.context_length`); `None`
/// when the model does not state one (`ModelText::max_positions`).
pub fn model_max_positions(model_dir: &std::path::Path) -> Option<u64> {
    crate::model_text::ModelText::open(model_dir)
        .ok()?
        .max_positions()
}

/// The longest context the model in `model_dir` offers with `scaling` (`--rope-scaling`): its
/// own limit, or the one its model card gives with YaRN (Qwen3 trained on 32,768: 131,072; Qwen3.5
/// / 3.6 / 3.8: 1,048,576), or the one a checkpoint whose configuration carries a rope scaling
/// states (`rope::context_limit`). `None`: the model states none. Every caller that sizes,
/// offers or clamps a context asks this.
pub fn offered_ctx(model_dir: &std::path::Path, scaling: rope::RopeScaling) -> Option<u64> {
    match model_spec(model_dir) {
        Ok(spec) => rope::context_limit(&spec, scaling),
        // (a configuration this build cannot read in full may still state a context)
        Err(_) => model_max_positions(model_dir),
    }
}

/// Clamps a requested context capacity to what the model offers with `scaling`
/// ([`offered_ctx`]), in whole KV chunks (never below one chunk). Used where one `--max-ctx`
/// applies to several models.
pub fn clamp_ctx_to_model(requested: u64, model_dir: &std::path::Path, scaling: rope::RopeScaling) -> u64 {
    let chunk = qwen3::KV_CHUNK;
    match offered_ctx(model_dir, scaling) {
        Some(max_pos) => align_served_ctx(requested.min((max_pos / chunk).max(1) * chunk)),
        None => align_served_ctx(requested),
    }
}

/// Rounds up to a whole KV chunk, saturating at the largest representable whole chunk.
// TODO(rusty-bends-overhaul): the result is a nonzero multiple of KV_CHUNK and the round-up cannot overflow.
pub(crate) fn align_served_ctx(requested: u64) -> u64 {
    let chunk = qwen3::KV_CHUNK;
    let largest = u64::MAX / chunk * chunk;
    crate::verified::align_up(requested.clamp(chunk, largest), chunk)
}

/// Runs the worker of a Direct model that `arg` names to its end, in the process that is that worker, and gives its exit
/// code (`None`: `arg` names none).
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub fn serve_direct_worker(arg: &str) -> Option<i32> {
    let entry = match arg {
        "--q4-direct-worker" => direct_worker::serve_worker,
        "--q3-direct-worker" => direct_worker::serve_dspine_worker,
        "--q4-direct-batch-worker" => qwen4::direct::batch_worker::serve_worker,
        "--q3-direct-batch-worker" => qwen3::direct::batch_worker::serve_worker,
        "--mg-direct-worker" => muse_glimmer::direct::worker::serve_worker,
        "--g4-direct-worker" => gemma4::direct::serve_worker,
        "--ik2-direct-worker" => inkling2::direct::worker::serve_worker,
        _ => return None,
    };
    Some(run_direct_worker(entry))
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn run_direct_worker(entry: fn() -> Result<(), String>) -> i32 {
    crate::signals::install();
    #[cfg(any(feature = "rattle", feature = "openrattle-native"))]
    crate::panic_guard::this_is_a_worker();
    direct_owner::tell_stoppable();
    let Err(e) = entry() else { return 0 };
    direct_left::tell_fault();
    eprintln!("Direct worker: {e}");
    2
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_off_per_request_is_refused_only_by_gemma4_graph_lanes() {
        for fam in [
            ModelFamily::Qwen3,
            ModelFamily::Qwen3Moe,
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen35Moe,
            ModelFamily::Qwen4Moe,
            ModelFamily::Inkling2,
        ] {
            for lanes in [1, 2, 4] {
                assert!(spec_off_per_request(fam, lanes, false), "{fam:?} lanes={lanes}");
            }
        }
        assert!(spec_off_per_request(ModelFamily::Gemma4, 1, false));
        assert!(!spec_off_per_request(ModelFamily::Gemma4, 2, false));
        assert!(spec_off_per_request(ModelFamily::Gemma4, 4, true), "Direct lanes choose per request");
        // the admission rule over that fact (verified `spec_off_admitted`)
        let admitted = crate::verified::spec_off_admitted;
        assert!(admitted(true, true, true));
        assert!(!admitted(true, false, true), "Gemma 4 lanes with a drafter refuse the opt-out");
        assert!(admitted(false, false, true), "no drafter: the plain decode anyway");
        assert!(admitted(true, false, false), "no opt-out: never refused");
    }

    #[test]
    fn clamp_ctx_respects_model_limit_in_whole_chunks() {
        let dir = std::env::temp_dir().join(format!("gaudium-clamp-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            r#"{"text_config":{"max_position_embeddings":40960}}"#,
        )
        .unwrap();
        assert_eq!(model_max_positions(&dir), Some(40960));
        let clamp = |n| clamp_ctx_to_model(n, &dir, rope::RopeScaling::Auto);
        assert_eq!(clamp(262144), 40960);
        assert_eq!(clamp(16384), 16384);
        assert_eq!(clamp(1), 4096);
        std::fs::write(dir.join("config.json"), "{}").unwrap();
        assert_eq!(clamp(262144), 262144);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn has_offcard_build_includes_qwen4_moe() {
        assert!(has_offcard_build(ModelFamily::Qwen4Moe));
        assert!(has_offcard_build(ModelFamily::Qwen3));
        assert!(has_offcard_build(ModelFamily::Gemma4));
        assert!(has_offcard_build(ModelFamily::Inkling2));
    }

    #[test]
    fn inkling2_lanes_supported_covers_k0_and_mtp_only() {
        use crate::verified::{DraftKind, LaneDrafter};
        let json = r#"{
          "architectures":["Inkling2LoopForConditionalGeneration"],
          "model_type":"inkling2_loop",
          "text_config":{
            "model_type":"inkling2_loop_text","hidden_size":2304,"num_hidden_layers":24,
            "vocab_size":201024,"num_attention_heads":24,"num_key_value_heads":8,"head_dim":128,
            "d_rel":16,"rel_extent":1024,"log_scaling_n_floor":8192,"log_scaling_alpha":0.1,
            "rms_norm_eps":1e-06,"local_layer_ids":[0],"sconv_kernel_size":4,
            "sliding_window_size":1024,"n_layers_per_attn_res_block":6,"n_routed_experts":128,
            "num_experts_per_tok":8,"intermediate_size":1152,
            "loop_config":{"core_start":6,"core_end":18,"num_passes":3,"gate_rank":64}
          }
        }"#;
        let mut spec = ModelSpec::from_config_json(json).unwrap();
        let asked = MoeLanes {
            asked: true,
            ..MoeLanes::default()
        };
        for routed in [false, true] {
            spec.moe_routed = routed;
            assert!(lanes_supported(&spec, asked, LaneDrafter::LdNone));
            let mtp_ok = MoeLanes {
                draft_kind: Some(DraftKind::DkMtp),
                ..asked
            };
            assert!(lanes_supported(&spec, mtp_ok, LaneDrafter::LdBatched));
            let dflash_bad = MoeLanes {
                draft_kind: Some(DraftKind::DkDFlash2),
                ..asked
            };
            assert!(!lanes_supported(&spec, dflash_bad, LaneDrafter::LdBatched));
            assert!(!lanes_supported(&spec, asked, LaneDrafter::LdDSpine));
            assert!(!lanes_supported(&spec, asked, LaneDrafter::LdOther));
            let optout = MoeLanes::default();
            assert!(!lanes_supported(&spec, optout, LaneDrafter::LdNone));
            assert!(!lanes_supported(&spec, optout, LaneDrafter::LdBatched));
            for serial in [
                MoeLanes {
                    fp8_calibrate: true,
                    ..asked
                },
                MoeLanes {
                    draft_fp8_calibrate: true,
                    ..asked
                },
                MoeLanes {
                    step_prefill: true,
                    ..asked
                },
                MoeLanes {
                    verify_check: 4,
                    ..asked
                },
                MoeLanes {
                    dump_on: true,
                    ..asked
                },
                MoeLanes {
                    mtp_dump_on: true,
                    ..asked
                },
            ] {
                assert!(!lanes_supported(&spec, serial, LaneDrafter::LdNone));
                assert!(!lanes_supported(
                    &spec,
                    MoeLanes {
                        draft_kind: Some(DraftKind::DkMtp),
                        ..serial
                    },
                    LaneDrafter::LdBatched
                ));
            }
        }
    }

    #[test]
    fn applies_penalties_and_logprobs_cover_qwen_lanes() {
        for fam in [
            ModelFamily::Qwen3,
            ModelFamily::Qwen35Dense,
            ModelFamily::Qwen35Moe,
            ModelFamily::Qwen4Moe,
            ModelFamily::MuseGlimmer,
        ] {
            for lanes in [1, 2, 4, 16] {
                assert!(applies_penalties(fam, lanes), "{fam:?} lanes={lanes}");
                assert!(has_logprob_readout(fam, lanes), "{fam:?} lanes={lanes}");
            }
        }
        for fam in [ModelFamily::Gemma4, ModelFamily::Inkling2] {
            for lanes in [1, 3] {
                assert!(applies_penalties(fam, lanes), "{fam:?} lanes={lanes}");
                assert!(has_logprob_readout(fam, lanes), "{fam:?} lanes={lanes}");
            }
        }
    }
}

#[cfg(test)]
mod lane_drafter_tests {
    use super::lane_drafter;
    use super::step_opts::GdnVerify;
    use crate::verified::LaneDrafter;

    #[test]
    fn the_batched_drafters_with_checkpointed_or_replayed_verify_rows_count_as_lane_drafters() {
        use crate::verified::DraftKind;
        for (kind, want) in [
            (DraftKind::DkDSpine, LaneDrafter::LdDSpine),
            (DraftKind::DkDFlash2, LaneDrafter::LdBatched),
            (DraftKind::DkMtp, LaneDrafter::LdBatched),
            (DraftKind::DkOther, LaneDrafter::LdOther),
        ] {
            for form in [GdnVerify::Checkpoint, GdnVerify::Replay] {
                assert_eq!(lane_drafter(Some(kind), form), want);
            }
            assert_eq!(lane_drafter(Some(kind), GdnVerify::Mme), LaneDrafter::LdOther);
        }
        assert_eq!(lane_drafter(None, GdnVerify::Checkpoint), LaneDrafter::LdNone);
    }

    #[test]
    fn lanes_take_the_replay_form_unless_a_form_was_named() {
        use super::{lane_verify, step_opts::StepOpts};
        let mut o = StepOpts::default();
        assert_eq!(lane_verify(&o, 1), GdnVerify::Checkpoint);
        assert_eq!(lane_verify(&o, 4), GdnVerify::Replay);
        o.gdn_verify_asked = true;
        assert_eq!(lane_verify(&o, 4), GdnVerify::Checkpoint);
        o.gdn_verify = GdnVerify::Mme;
        assert_eq!(lane_verify(&o, 4), GdnVerify::Mme);
    }

    #[test]
    fn lanes_supported_admits_qwen4_without_moe_lanes_and_refuses_cached_experts() {
        use super::{lanes_supported, MoeLanes};
        use crate::model_spec::{ModelFamily, ModelSpec};
        let hybrid = r#"{"text_config": {"hidden_size": 2048, "vocab_size": 248320,
            "num_hidden_layers": 4, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
            "linear_conv_kernel_dim": 4, "num_experts": 256, "num_experts_per_tok": 8,
            "moe_intermediate_size": 512}}"#;
        let q35 = ModelSpec::from_config_json(hybrid).unwrap();
        assert_eq!(q35.family, ModelFamily::Qwen35Moe);
        let mut q4 = q35.clone();
        q4.family = ModelFamily::Qwen4Moe;

        for d in [LaneDrafter::LdNone, LaneDrafter::LdBatched] {
            // Qwen4-MoE supports lanes by default (`asked: true`) without requiring `--moe-form routed`.
            assert!(lanes_supported(
                &q4,
                MoeLanes {
                    asked: true,
                    ..Default::default()
                },
                d
            ));
            assert!(lanes_supported(
                &q4,
                MoeLanes {
                    asked: true,
                    routed: true,
                    cached: false,
                    ..Default::default()
                },
                d
            ));
            // Capped expert cache (`--moe-cache-mb > 0`) is refused.
            assert!(!lanes_supported(
                &q4,
                MoeLanes {
                    asked: true,
                    routed: true,
                    cached: true,
                    ..Default::default()
                },
                d
            ));
        }
            // Unsupported drafter is refused.
        assert!(!lanes_supported(&q4, MoeLanes::default(), LaneDrafter::LdOther));
        assert!(!lanes_supported(&q4, MoeLanes::default(), LaneDrafter::LdDSpine));
        // Explicit `--moe-lanes <id>=off` (`asked == false`) is honored for Qwen4-MoE.
        assert!(!lanes_supported(
            &q4,
            MoeLanes {
                asked: false,
                ..Default::default()
            },
            LaneDrafter::LdNone
        ));
        assert!(!lanes_supported(
            &q4,
            MoeLanes {
                asked: false,
                ..Default::default()
            },
            LaneDrafter::LdBatched
        ));

        // Qwen3 dense / Qwen3.5-MoE still follow `lanes.bend` unchanged.
        let mut q3 = q35.clone();
        q3.family = ModelFamily::Qwen3;
        q3.n_experts = 0;
        assert!(lanes_supported(&q3, MoeLanes::default(), LaneDrafter::LdNone));
        assert!(!lanes_supported(&q35, MoeLanes::default(), LaneDrafter::LdNone));
    }

    #[test]
    fn gemma4_lane_job_exclusive_and_lanes_supported_rules() {
        use super::{lanes_supported, GenParams, LaneJob, MoeLanes};
        use crate::audio::ClipFeatures;
        use crate::vision::PreparedImage;

        let mk_job = |has_img: bool, has_aud: bool| LaneJob {
            id: 1,
            prompt: vec![1, 2],
            params: GenParams::default(),
            images: has_img.then(|| {
                vec![PreparedImage {
                    src_width: 1,
                    src_height: 1,
                    width: 1,
                    height: 1,
                    grid_h: 1,
                    grid_w: 1,
                    row_len: 1,
                    merge: 1,
                    pixels: vec![0],
                }]
            }),
            audio: has_aud.then(|| {
                vec![ClipFeatures {
                    frames: 1,
                    tokens: 1,
                    mel: vec![0.0],
                }]
            }),
            cancel: Default::default(),
            out: Box::new(|_| {}),
        };
        let g4_shares = super::gemma4::Gemma4Engine::vision_shares_decode_rope_policy();
        assert!(
            g4_shares,
            "Gemma 4 shares engine-wide request media state and must keep vision_shares_decode_rope = true"
        );
        let _g4_trait_fn: fn(&super::gemma4::Gemma4Engine) -> bool =
            <super::gemma4::Gemma4Engine as super::GenEngine>::vision_shares_decode_rope;
        assert!(!mk_job(false, false).exclusive(g4_shares));
        assert!(mk_job(true, false).exclusive(g4_shares));
        assert!(mk_job(false, true).exclusive(g4_shares));
        assert!(mk_job(true, true).exclusive(g4_shares));
        assert!(!mk_job(false, false).exclusive(false));
        assert!(!mk_job(true, false).exclusive(false));
        assert!(mk_job(false, true).exclusive(false));
        assert!(mk_job(true, true).exclusive(false));

        let g4 = super::gemma4::tests::e2b();
        let moe = MoeLanes::default();
        assert!(lanes_supported(&g4, moe, LaneDrafter::LdNone));
        assert!(lanes_supported(&g4, moe, LaneDrafter::LdBatched));
        assert!(!lanes_supported(&g4, moe, LaneDrafter::LdDSpine));
        assert!(!lanes_supported(&g4, moe, LaneDrafter::LdOther));
    }
}

#[cfg(test)]
mod checkpoint_fixtures;

#[cfg(test)]
mod neutral_graph_fixtures;

#[cfg(test)]
mod serial_tests;

#[cfg(test)]
mod test_dir;

#[cfg(feature = "rapid-family")]
pub mod rapid_family;

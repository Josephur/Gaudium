//! Image-input hooks of `Qwen3Engine` (kept apart from the text engine).
//!
//! A request with images does three extra things, all before the first prefill tile:
//! 1. lays the prompt out (image-pad spans, M-RoPE positions),
//! 2. rewrites the decoder's slot-indexed RoPE rows from the first image slot on
//!    (`engine/rope.rs`),
//! 3. runs the vision tower per image, leaving the merged embeddings in HBM (an image whose rows
//!    all lie inside a prefix reused from the previous request is skipped: `engine/shared/prefix_cache.rs`).
//!
//! During prefill, each tile's image-pad rows are overwritten on the device with those
//! embeddings right after the tile's embedding gather. Decode needs nothing: it reads the RoPE
//! table by KV slot. A text-only request only restores the rows it reads that an earlier
//! request changed.
//!
//! For speculative methods: `last_prompt_layout()` gives the per-row position table and the
//! image span list (lookup must not match inside a span; positions past the prompt are
//! `slot + delta`), `vision_embeddings_addr()` the HBM buffer drafters must read image-slot
//! embeddings from (row `ImageSpan::emb_row + offset`), never the image-pad token embedding.

use std::time::Instant;

use super::{Qwen3Config, Qwen3Engine};
use crate::engine::rope;
use crate::model_spec::ModelSpec;
use crate::verified::vis_plan_raise;
use crate::vision::mrope::layout_prompt;
use crate::vision::vit::VisionTower;
use crate::vision::{PreparedImage, PromptLayout, VisionReport, VisionSpec};

pub(super) use crate::engine::graph_shared::VisionRequestState;

impl Qwen3Config {
    /// Patches of the largest image the vision tower is planned for: the explicit cap raised to
    /// every image size to precompile (verified `vis_plan_raise`). 0: no image input.
    pub(crate) fn vision_plan_patches(&self) -> u64 {
        self.vision_precompile
            .iter()
            .copied()
            .fold(self.vision_max_patches, vis_plan_raise)
    }
}

/// Plans the vision tower when the configuration asks for image input.
pub(super) fn plan_vision(
    spec: &ModelSpec,
    cfg: &Qwen3Config,
) -> Result<Option<VisionTower>, String> {
    crate::engine::graph_shared::plan_vision(spec, cfg, || Ok(()))
}

impl Qwen3Engine {
    /// Vision geometry of the loaded tower (`None`: the engine was loaded without image input).
    pub fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision.as_ref().map(VisionTower::spec)
    }

    /// Largest image (patches) and most image tokens per request the tower was planned for.
    pub fn vision_limits(&self) -> Option<(u64, u64)> {
        self.vision
            .as_ref()
            .map(|v| (v.max_patches(), v.max_tokens()))
    }

    /// Hands the images of the NEXT `generate` call to the engine, in prompt order. The prompt
    /// must hold one expanded image-pad run per image (`vision::mrope::expand_image_pads`).
    pub fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Result<(), String> {
        let Some(tower) = self.vision.as_ref() else {
            return Err(
                "this engine was loaded without image input (vision_max_patches = 0)".into(),
            );
        };
        self.vision_req.set_images(tower, images)
    }

    /// Vision timings of the last request (`None` if it had no images).
    pub fn last_vision_report(&self) -> Option<&VisionReport> {
        self.vision_req.last_report.as_ref()
    }

    /// Positions and image spans of the last image request.
    pub fn last_prompt_layout(&self) -> Option<&PromptLayout> {
        self.vision_req.last_layout.as_ref()
    }

    /// HBM address of the image embeddings `{HID, tokens}` BF16 of the current request (`None`
    /// when loaded without vision or in host-vision mode).
    pub fn vision_embeddings_addr(&self) -> Option<u64> {
        self.vision.as_ref().and_then(VisionTower::embeddings_addr)
    }

    /// Reads the image embeddings of the last image request (`tokens x HID` BF16, rows in prompt
    /// order; from host RAM in host-vision mode, else D2H from HBM).
    pub fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        self.vision_req.read_embeddings(&self.dev, self.vision.as_ref())
    }

    /// Releases per-request host vision embedding buffers after a request finishes.
    pub fn release_vision_embeddings(&mut self) {
        if let Some(tower) = self.vision.as_mut() {
            tower.release_host_embeddings();
        }
    }

    /// Start of a request, before its prefix plan: takes the images handed over and lays the
    /// prompt out (image-pad spans, M-RoPE positions). `None`: a text-only request, or an
    /// engine without image input. Nothing touches the device here.
    pub(super) fn vision_prepare(
        &mut self,
        prompt_ids: &[i32],
    ) -> Result<Option<(Vec<PreparedImage>, PromptLayout)>, String> {
        let images = std::mem::take(&mut self.vision_req.pending);
        self.vision_req.last_report = None;
        self.vision_req.last_layout = None;
        let Some(tower) = self.vision.as_ref() else {
            return Ok(None);
        };
        if images.is_empty() {
            return Ok(None);
        }
        let grids: Vec<(usize, usize)> = images.iter().map(|i| (i.grid_h, i.grid_w)).collect();
        let layout = layout_prompt(prompt_ids, &grids, tower.spec())?;
        if layout.image_tokens() as u64 > tower.max_tokens() {
            return Err(format!(
                "the prompt holds {} image tokens; the vision embedding buffer was planned for {}",
                layout.image_tokens(),
                tower.max_tokens()
            ));
        }
        Ok(Some((images, layout)))
    }

    /// What the rows of a request hold besides its tokens, without touching device state: the
    /// form of its positions, then its pictures (what `Self::prefix_images` will be).
    pub(super) fn prompt_marks(
        &self,
        prompt_ids: &[i32],
        images: &[PreparedImage],
        max_new: u64,
    ) -> Vec<super::prefix_cache::ImageId> {
        let (form, _) = self.rope.plan.choose(prompt_ids.len() as u64, max_new, self.max_ctx);
        let mut marks: Vec<_> = rope::positions_id(form).into_iter().collect();
        marks.extend(self.prompt_image_ids(prompt_ids, images));
        marks
    }

    /// Computes image prefix-cache keys for `(prompt_ids, images)` without touching device state.
    fn prompt_image_ids(
        &self,
        prompt_ids: &[i32],
        images: &[PreparedImage],
    ) -> Vec<super::prefix_cache::ImageId> {
        let Some(tower) = self.vision.as_ref() else {
            return Vec::new();
        };
        if images.is_empty() {
            return Vec::new();
        }
        let grids: Vec<(usize, usize)> = images.iter().map(|i| (i.grid_h, i.grid_w)).collect();
        match layout_prompt(prompt_ids, &grids, tower.spec()) {
            Ok(layout) if (layout.image_tokens() as u64) <= tower.max_tokens() => {
                super::prefix_cache::image_ids(images, &layout)
            }
            _ => Vec::new(),
        }
    }

    /// Start of a request, after its prefix plan: gives the rows of the position tables this
    /// request reads its positions (`engine/rope.rs`) and runs the tower when the request has
    /// images. `resume`: the prefill starts at this row; an image whose rows all lie before it
    /// is not encoded again (no tile of this request reads its embeddings: its rows are among
    /// the reused ones, which the verified rule only allows for the same picture at the same
    /// place). Everything is synchronized on return (success or error).
    pub(super) fn vision_begin_request(
        &mut self,
        prepared: Option<(Vec<PreparedImage>, PromptLayout)>,
        prompt_len: usize,
        max_new: u64,
        resume: usize,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<(Option<PromptLayout>, bool), String> {
        let _media = prepared.as_ref().map(|_| crate::live_report::busy("encoding images"));
        let tables = (self.weights_addr["rope_c"], self.weights_addr["rope_s"]);
        let sections = self.vision.as_ref().map_or([0; 3], |t| t.spec().mrope_section);
        let t_rope = Instant::now();
        let rope_rows = self.rope.begin(
            &self.dev,
            tables,
            prepared.as_ref().map(|(_, l)| (l, sections)),
            prompt_len.saturating_add(max_new as usize).saturating_add(rope::ROW_MARGIN),
        )?;
        let rope_ms = t_rope.elapsed().as_secs_f64() * 1000.0;
        if self.verbose && rope_rows > 0 {
            eprintln!(
                "[gaudium] positions: {:?}{}; {rope_rows} table rows written in {rope_ms:.1} ms",
                self.rope.form,
                if prepared.is_some() { " with pictures" } else { "" },
            );
        }
        let Some(tower) = self.vision.as_mut() else {
            return Ok((None, false));
        };
        let Some((images, layout)) = prepared else {
            tower.release_host_embeddings();
            return Ok((None, false));
        };

        let dev = &self.dev;
        let (cache, drv) = (&self.cache, self.driver_version.as_str());
        let run = |tower: &mut VisionTower| -> Result<Option<VisionReport>, String> {
            let compile0 = tower.compile_ms();
            let t_enc = Instant::now();
            let reusable: Vec<(usize, usize, [u64; 2])> = images
                .iter()
                .zip(&layout.spans)
                .filter(|(_, span)| span.end() <= resume)
                .map(|(img, span)| {
                    (
                        span.emb_row,
                        img.n_tokens(),
                        crate::engine::qwen3::prefix_cache::pixel_digest(
                            &img.pixels,
                            (img.grid_h, img.grid_w),
                        ),
                    )
                })
                .collect();
            tower.begin_request_with_reuse(layout.image_tokens(), &reusable)?;
            let mut prep_ms = 0.0;
            let mut reused_images = 0usize;
            for (img, span) in images.iter().zip(&layout.spans) {
                if span.end() <= resume {
                    reused_images += 1;
                    continue;
                }
                let (p_ms, cancelled) =
                    tower.encode_image(dev, cache, drv, img, span.emb_row, is_cancelled)?;
                prep_ms += p_ms;
                if cancelled {
                    tower.sync(dev)?;
                    tower.release_host_embeddings();
                    return Ok(None);
                }
            }
            tower.sync(dev)?;
            let compile_ms = tower.compile_ms() - compile0;
            let total_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
            Ok(Some(VisionReport {
                images: images.len(),
                reused_images,
                patches: images.iter().map(|i| i.n_patches() as u64).sum(),
                image_tokens: layout.image_tokens() as u64,
                prep_ms,
                encode_ms: (total_ms - prep_ms - compile_ms).max(0.0),
                compile_ms,
                rope_ms,
                rope_rows,
                rope_delta: layout.delta,
            }))
        };
        match run(tower) {
            Ok(Some(report)) => {
                self.vision_req.last_report = Some(report);
                self.vision_req.last_layout = Some(layout.clone());
                Ok((Some(layout), false))
            }
            Ok(None) => Ok((None, true)),
            Err(e) => {
                // never return with tower launches queued
                let _ = tower.sync(dev);
                Err(e)
            }
        }
    }

    /// Overwrites the image-pad rows of the prefill tile `[pos, pos + tile_len)` at `x0_addr`
    /// (`{HID, T}` BF16, feature-fastest, so a span is one contiguous run) with the tower's
    /// embeddings. Enqueued on the compute stream (`VisCard`) or uploaded via H2D (`VisHost`)
    /// right after the tile's embedding gather.
    pub(super) fn vision_splice_tile(
        &mut self,
        layout: &PromptLayout,
        pos: usize,
        tile_len: usize,
        x0_addr: u64,
    ) -> Result<(), String> {
        let Some(tower) = self.vision.as_mut() else {
            return Ok(());
        };
        let runs: Vec<(usize, usize, usize)> = layout.overlaps(pos, pos + tile_len).collect();
        tower
            .splice_tile_runs(&self.dev, &runs, pos, 0, x0_addr)
            .map(|_| ())
    }
}
